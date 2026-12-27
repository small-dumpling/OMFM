"""Online OMFM training (Algorithm 1)."""

import random
from collections import deque
from itertools import chain

import h5py
import torch

from .data import TRAIN_ICS, check_split
from .model import OMFM

CONTEXT = 4
REPLAY_CAPACITY, REPLAY_COUNT = 256, 3
BETA = 10.0


def fixed_ic_weights(costs, groups):
    """Eq. 10. Every group retains at least one of five controls after removing four."""
    ids = torch.arange(TRAIN_ICS, device=costs.device)
    member = groups[:, None, :] == ids[None, :, None]
    logits = (-BETA * costs.double()[:, None, :]).masked_fill(~member, -torch.inf)
    return logits.softmax(dim=-1).mean(dim=1).float()


def sample_batch(episodes, step_seed):
    """Draw disjoint contexts and targets and independent flow noise in each environment."""
    states, actions, costs, groups = (torch.stack(values) for values in zip(*episodes, strict=True))
    device = states.device
    batch, count, horizon, control_dim = actions.shape
    indices, noise, alpha = [], [], []
    for i in range(batch):
        seed = step_seed + i * 9173
        rng = torch.Generator(device=device).manual_seed(seed + 0x51F15EED)
        indices.append(torch.randperm(count, device=device, generator=rng))
        rng.manual_seed(seed)
        noise.append(torch.randn(count - CONTEXT, horizon, control_dim, device=device, generator=rng))
        alpha.append(torch.rand(count - CONTEXT, device=device, generator=rng))
    perm = torch.stack(indices)
    row = torch.arange(batch, device=device)[:, None]
    context = (row, perm[:, :CONTEXT].sort().values)
    target = (row, perm[:, CONTEXT:].sort().values)
    weights = fixed_ic_weights(costs[target], groups[target])
    return (
        states[context],
        actions[context],
        states[target].flatten(0, 1),
        actions[target].flatten(0, 1),
        weights,
        torch.cat(noise),
        torch.cat(alpha),
    )


def losses(
    model, context_states, context_actions, states, actions, weights, noise, alpha, calibrate=False
):
    z = model.encode(context_states, context_actions, calibrate)
    z = z.repeat_interleave(weights.shape[1], 0)
    states = states * model.mask
    error = model.flow.loss(actions, states[:, 0], z, noise, alpha)
    generation = (weights * error.reshape_as(weights)).sum(1).mean()
    # Each environment contributes exactly 21 equally weighted dynamics targets.
    dynamics = model.predictor.loss(states, actions, z.detach(), model.mask, model.basis)
    return generation, dynamics


def capture_backward(model, batch):
    """Reuse the forward and backward kernels once replay yields a fixed batch size."""
    inputs = tuple(x.clone() for x in batch)
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        gen, dyn = losses(model, *inputs)
        (gen + dyn).backward()

    def replay(batch):
        for dst, src in zip(inputs, batch, strict=True):
            dst.copy_(src)
        graph.replay()
        return gen, dyn

    return replay


def train(task, root, output, seed, args):
    # Warm-up and graph capture must use the same non-default CUDA stream.
    stream = torch.cuda.Stream() if args.device == "cuda" else None
    with torch.cuda.stream(stream):
        _train(task, root, output, seed, args)
    if stream is not None:
        stream.synchronize()


def _train(task, root, output, seed, args):
    torch.manual_seed(seed)
    model = OMFM(task, args.partial).to(args.device, non_blocking=True)
    optimizer = torch.optim.Adam(
        [
            dict(params=chain(model.encoder.parameters(), model.flow.parameters()), lr=1e-3),
            dict(params=model.predictor.parameters(), lr=1e-3),
        ]
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "checkpoint.pt"
    if path.exists():
        raise FileExistsError(f"{path} already exists. Use a new output directory or --stage test")
    replay = deque(maxlen=REPLAY_CAPACITY)
    backward = None
    with h5py.File(root / "train.h5", "r") as data:
        check_split(data, task, "train", seed, args.train_envs)
        fields = [data[name] for name in ("states", "actions", "J", "groups")]
        for env in range(args.train_envs):
            current = tuple(
                torch.from_numpy(field[env]).to(args.device, non_blocking=True) for field in fields
            )
            # Sample past environments once on arrival. Refresh contexts at each update.
            rng = random.Random(seed + env * 65537)
            past = rng.sample(list(replay), min(REPLAY_COUNT, len(replay)))
            optimizer.param_groups[0]["lr"] = 1e-3 if env < 100 else 5e-5
            optimizer.param_groups[1]["lr"] = 1e-3 if env < 500 else 3e-4
            for inner in range(task.UPDATES):
                step = env * task.UPDATES + inner
                batch = sample_batch([current, *past], seed + step * 1009)
                if args.device == "cuda" and env == REPLAY_COUNT + 3 and inner == 0:
                    backward = capture_backward(model, batch)
                if backward is None:
                    optimizer.zero_grad(set_to_none=True)
                    gen, dyn = losses(model, *batch, calibrate=(step == 0))
                    (gen + dyn).backward()
                else:
                    gen, dyn = backward(batch)
                if not torch.isfinite(gen + dyn):
                    raise FloatingPointError(f"Nonfinite loss at environment {env + 1}")
                optimizer.step()
            replay.append(current)
            if (env + 1) % 250 == 0 or env + 1 == args.train_envs:
                print(
                    f"  Trained {env + 1}/{args.train_envs}  flow={gen.item():.5f}  dynamics={dyn.item():.5f}"
                )
    torch.save(
        dict(
            task=task.NAME,
            seed=seed,
            partial=args.partial,
            train_envs=args.train_envs,
            updates=args.train_envs * task.UPDATES,
            model=model.state_dict(),
        ),
        path,
    )
