"""Generate the trajectory stream and the held-out environments in Appendix C."""

import hashlib
from functools import partial

import h5py
import numpy as np
import torch

from . import pendulum

TRAIN_ICS, PER_IC, TEST_ICS = 5, 5, 10


def _rng(prefix, key, index=0):
    digest = hashlib.blake2b(f"{prefix}|{key}|{index}".encode(), digest_size=16).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def streams(task, seed, split, ids):
    # Each draw is independent of the solver batch size and of other splits.
    offset = {"train": 0, "test": 1000003}[split]
    tag = "online_shift|" if task is pendulum else ""
    return [partial(_rng, f"{seed + offset}|{split}|{tag}{i}") for i in ids]


def select_trajectories(cost, actions):
    """Store the best control and a diverse sample of near-best and higher costs."""
    order = np.argsort(cost)
    best = cost[order[0]]
    chosen = [order[0]]
    actions = actions.reshape(len(cost), -1)
    distance = np.full(len(cost), np.inf)

    def add(indices):
        pool = [j for j in indices if j not in chosen]
        if pool:
            diff = actions - actions[chosen[-1]]
            np.minimum(distance, np.mean(diff**2, axis=1), out=distance)
            chosen.append(pool[np.argmax(distance[pool])])

    near = order[cost[order] <= max(1.2 * best, best + 1e-3)]
    add(near)
    add(near)
    add(order[round(0.25 * len(order)) : round(0.6 * len(order))])
    add(order[cost[order] <= max(15 * np.median(cost), 50 * best)])
    return (chosen + [j for j in order if j not in chosen])[:PER_IC]


def _collect(task, device, initial, params, pools):
    size = len(pools[0][0])
    controls = np.concatenate([p[0] for p in pools])
    gains = None if pools[0][1] is None else np.concatenate([p[1] for p in pools])
    states, actions = task.simulate(
        np.repeat(initial, size, 0), controls, np.repeat(params, TRAIN_ICS * size, 0), device, gains
    )
    cost = task.objective(states[:, 1:], actions)
    if not torch.isfinite(cost).all():
        raise ValueError("Nonfinite proposal cost")
    return tuple(
        x.cpu().numpy().reshape(len(pools), size, *x.shape[1:]) for x in (states, actions, cost)
    )


def training_batch(task, draws, device):
    params = np.stack([task.parameters(draw("environment"), 0) for draw in draws])
    initial = np.concatenate([task.initial_states(draw, "query_ic", TRAIN_ICS) for draw in draws])
    groups = [(draw, ic) for draw in draws for ic in range(TRAIN_ICS)]
    pools = [task.proposals(draw, ic) for draw, ic in groups]
    base = _collect(task, device, initial, params, pools)
    refined = [
        task.refine(draw, ic, pools[i], base[1][i], base[2][i]) for i, (draw, ic) in enumerate(groups)
    ]
    extra = _collect(task, device, initial, params, refined)
    states, actions, costs = [np.concatenate(pair, axis=1) for pair in zip(base, extra, strict=True)]
    selected = np.stack([select_trajectories(c, u) for c, u in zip(costs, actions, strict=True)])
    order = np.stack([draw("trajectory_order").permutation(TRAIN_ICS * PER_IC) for draw in draws])
    batch = np.arange(len(draws))[:, None]
    result = {"groups": (order // PER_IC).astype(np.int64)}
    for key, x in [("states", states), ("actions", actions), ("J", costs)]:
        stored = x[np.arange(len(groups))[:, None], selected]
        stored = stored.reshape(len(draws), TRAIN_ICS * PER_IC, *x.shape[2:])
        result[key] = stored[batch, order].astype(np.float32)
    return result


def test_batch(task, draws, shifts, device):
    params = np.stack(
        [task.parameters(draw("environment"), shift) for draw, shift in zip(draws, shifts, strict=True)]
    )
    x = np.concatenate([task.initial_states(draw, "context_ic", 1) for draw in draws])
    u = np.stack([task.random_control(draw("context_action")) for draw in draws])
    states, actions = task.simulate(x, u, params, device)
    initial = np.stack([task.initial_states(draw, "eval_ic", TEST_ICS) for draw in draws])
    return dict(
        params=params,
        ood=shifts,
        initial=initial.astype(np.float32),
        states=states.cpu().numpy().astype(np.float32)[:, None],
        actions=actions.cpu().numpy().astype(np.float32)[:, None],
    )


def test_shifts(task, ids, count):
    j = ids - count // 2
    # KS1D alternates lower and upper intervals. Pendulum has a single shifted mixture.
    return np.where(j < 0, 0, 1 if task is pendulum else 2 * (j % 2) - 1)


def generate(task, root, seed, train_envs, test_envs, device):
    """Only the test file contains environment parameters, for scoring after selection."""
    root.mkdir(parents=True, exist_ok=True)
    for split, count in [("train", train_envs), ("test", test_envs)]:
        path = root / f"{split}.h5"
        batch_size = (32 if task is pendulum else 24) if split == "train" else 100
        with h5py.File(path, "x") as h:
            h.attrs.update(task=task.NAME, seed=seed, split=split, count=count)
            if split == "test":
                h.attrs["ood_protocol"] = task.OOD
            for start in range(0, count, batch_size):
                stop = min(start + batch_size, count)
                ids = np.arange(start, stop)
                draws = streams(task, seed, split, ids)
                if split == "train":
                    rows = training_batch(task, draws, device)
                else:
                    rows = test_batch(task, draws, test_shifts(task, ids, count), device)
                if np.abs(rows["actions"]).max() > task.BOUND:
                    raise ValueError("Control exceeds the admissible bound")
                for name, a in rows.items():
                    if not np.isfinite(a).all():
                        raise ValueError(f"Nonfinite {split} {name}")
                    if start == 0:
                        h.create_dataset(name, (count, *a.shape[1:]), dtype=a.dtype)
                    h[name][start:stop] = a
                if start == 0 or stop == count or stop // 250 > start // 250:
                    print(f"  Generated {split} environments {stop}/{count}")
            h.attrs["complete"] = True


def check_split(h, task, split, seed, count):
    expected = dict(task=task.NAME, split=split, seed=seed, count=count, complete=True)
    if split == "test" and h.attrs.get("ood_protocol") != task.OOD:
        raise ValueError("Different OOD protocol. Regenerate the data in a new output directory")
    if any(h.attrs.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Incomplete or mismatched {split} data in {h.filename}")
    if split == "test" and not np.array_equal(h["ood"][:], test_shifts(task, np.arange(count), count)):
        raise ValueError("Unexpected ID/OOD labels")
    n = TRAIN_ICS * PER_IC if split == "train" else 1
    if h["states"].shape != (count, n, task.HORIZON + 1, task.STATE_DIM) or h["actions"].shape != (
        count,
        n,
        task.HORIZON,
        task.CONTROL_DIM,
    ):
        raise ValueError("Unexpected state or control dimensions")
