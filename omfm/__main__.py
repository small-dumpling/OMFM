"""Run the same data, training and evaluation protocol for each seed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import data, ks1d, pendulum
from .evaluate import evaluate
from .train import train

TASKS = {task.NAME: task for task in (pendulum, ks1d)}


def arguments():
    parser = argparse.ArgumentParser(prog="sh run.sh", description=__doc__)
    parser.add_argument("task", nargs="?", choices=["all", *TASKS], default="all")
    parser.add_argument("--stage", choices=["all", "generate", "train", "test"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20260905, 20260906, 20260907])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--train-envs", type=int, default=3000)
    parser.add_argument("--test-envs", type=int, default=100)
    parser.add_argument("--partial", action="store_true", help="Use the KS1D observation mask")
    args = parser.parse_args()
    if args.partial and args.task != ks1d.NAME:
        parser.error("--partial requires ks1d_dissipation")
    if args.train_envs < 1 or args.test_envs < 2 or args.test_envs % 2:
        parser.error("Use a positive training count and a positive even test count")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= s < 2**32 for s in args.seeds):
        parser.error("Seeds must be distinct unsigned 32-bit integers")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Install a CUDA build of PyTorch or pass --device cpu")
    return args


def run(task, args):
    setting = "partial" if args.partial else "full"
    folder = args.output / task.NAME
    results = []
    for seed in args.seeds:
        root = folder / str(seed)
        output = root / setting
        print(f"{task.NAME}  {setting}  seed={seed}  {args.device}  {root}")
        if args.stage in ("all", "generate"):
            data.generate(task, root, seed, args.train_envs, args.test_envs, args.device)
        if args.stage in ("all", "train"):
            train(task, root, output, seed, args)
        if args.stage in ("all", "test"):
            results.append(evaluate(task, root, output, seed, args))
    if results:
        means = {k: float(np.mean([row[k] for row in results])) for k in ("ALL", "ID", "OOD")}
        summary = dict(
            task=task.NAME,
            setting=setting,
            seeds=args.seeds,
            ood_protocol=task.OOD,
            train_envs=args.train_envs,
            test_envs=args.test_envs,
            per_seed=results,
            mean_J=means,
        )
        path = folder / f"summary_{setting}.json"
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Mean J over {len(results)} run(s)  {means}  {path}")


def main():
    args = arguments()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    for task in TASKS.values() if args.task == "all" else [TASKS[args.task]]:
        run(task, args)


if __name__ == "__main__":
    main()
