"""Frozen, predictor-ranked open-loop evaluation (Algorithm 1, stage 2)."""

import h5py
import numpy as np
import torch

from . import ks1d
from .data import TEST_ICS, check_split
from .model import OMFM

CANDIDATES = 16


@torch.inference_mode()
def select(model, task, states, actions, initial, generator):
    """Rank using observations and the learned predictor only (Eqs. 14–15)."""
    context = model.encode(states[None], actions[None])
    context = context.expand(len(initial) * CANDIDATES, -1)
    x = (initial * model.mask).repeat_interleave(CANDIDATES, 0)
    noise = torch.randn(len(x), task.HORIZON, task.CONTROL_DIM, device=x.device, generator=generator)
    controls = model.flow.sample(x, context, noise)
    prediction = model.predictor.rollout(x, controls, context, model.mask, model.basis)
    scores = task.objective(prediction, controls, model.mask).view(len(initial), CANDIDATES)
    winner = scores.argmin(1)
    indices = torch.arange(len(initial), device=x.device) * CANDIDATES + winner
    return controls[indices].cpu().numpy(), scores.cpu().numpy()


def evaluate(task, root, output, seed, args):
    checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
    expected = dict(
        task=task.NAME,
        seed=seed,
        train_envs=args.train_envs,
        partial=args.partial,
        updates=args.train_envs * task.UPDATES,
    )
    if any(checkpoint.get(key) != value for key, value in expected.items()):
        raise ValueError("Checkpoint does not match this experiment")
    model = OMFM(task, args.partial)
    model.load_state_dict(checkpoint["model"])
    model.to(args.device, non_blocking=True).eval().requires_grad_(False)
    generator = torch.Generator(device=args.device).manual_seed(seed + 1000003)
    controls, scores = [], []
    with h5py.File(root / "test.h5", "r") as data:
        check_split(data, task, "test", seed, args.test_envs)
        for env in range(args.test_envs):
            observed = [
                torch.from_numpy(data[key][env]).to(args.device, non_blocking=True)
                for key in ("states", "actions", "initial")
            ]
            chosen, predicted = select(model, task, *observed, generator)
            controls.append(chosen)
            scores.append(predicted)
            if (env + 1) % 50 == 0:
                print(f"  Ranked candidates in {env + 1}/{args.test_envs} environments")
        if not np.isfinite(scores).all() or not np.isfinite(controls).all():
            raise FloatingPointError("Nonfinite predictions or controls")
        if np.max(np.abs(controls)) > task.BOUND:
            raise ValueError("Selected control exceeds the admissible bound")
        # All decisions are final before the physical parameters are read.
        initial = data["initial"][:].reshape(-1, task.STATE_DIM)
        params = data["params"][:].repeat(TEST_ICS, axis=0)
        shifts = data["ood"][:]
    selected = np.concatenate(controls)
    states, executed = task.simulate(initial, selected, params, args.device)
    cost = task.objective(states[:, 1:], executed).cpu().numpy().reshape(args.test_envs, TEST_ICS)
    if not np.isfinite(cost).all():
        raise FloatingPointError("Nonfinite physical cost")
    result = dict(
        seed=seed,
        ALL=float(cost.mean()),
        ID=float(cost[shifts == 0].mean()),
        OOD=float(cost[shifts != 0].mean()),
    )
    print(f"  {cost.size} decisions  {result}")
    states = states.cpu().numpy().reshape(*cost.shape, task.HORIZON + 1, task.STATE_DIM)
    np.savez(
        output / "test.npz",
        ood=shifts,
        predicted_J=scores,
        selected=np.argmin(scores, axis=2),
        controls=controls,
        states=states,
        J=cost,
    )
    plot_examples(task, output, states, np.array(controls), cost)
    return result


def plot_examples(task, output, states, controls, cost):
    """Plot the first initial condition in the first ID and OOD environments."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 5), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True)
    time = np.arange(task.HORIZON + 1) * task.DT
    for col, (label, env) in enumerate([("ID", 0), ("OOD", len(states) // 2)]):
        top, bottom = axes[:, col]
        top.set_title(f"{label}    J = {cost[env, 0]:.4f}")
        x, u = states[env, 0], controls[env, 0]
        if task is ks1d:
            for ax, values, title in [(top, x, "Grid index"), (bottom, u, "Actuator")]:
                scale = (
                    task.BOUND
                    if ax is bottom
                    else max(abs(states[[0, len(states) // 2], 0]).max(), 1e-8)
                )
                image = ax.imshow(
                    values.T,
                    cmap="RdBu_r",
                    vmin=-scale,
                    vmax=scale,
                    extent=[0, time[-1], -0.5, values.shape[1] - 0.5],
                    aspect="auto",
                    origin="lower",
                    interpolation="nearest",
                )
                ax.set_ylabel(title)
                fig.colorbar(image, ax=ax)
        else:
            top.plot(time, x, label=["Angle", "Angular velocity"])
            top.legend()
            bottom.stairs(u[:, 0], time, baseline=None)
            bottom.set_ylabel("Control")
        bottom.set_xlabel("Time")
    fig.savefig(output / "examples.png", dpi=160)
