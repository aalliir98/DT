"""Paired evaluations. Predictions and search receive the observed prefix only."""
import argparse
import csv
from pathlib import Path

import ioh
import numpy as np
import torch

from .data import ALGORITHMS, DIM, K, POP
from .model import TrajectoryTransformer
from .policy import EliteTransformer, propose
from .search import incumbent, refine, score


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = TrajectoryTransformer()
    model.load_state_dict(saved["model"])
    return model.eval(), saved


@torch.inference_mode()
def forecast(model, history):
    return model(torch.tensor(history, dtype=torch.float32)).double().numpy()


def rollout(model, prefix, truth=None):
    """With truth, insert observation t only AFTER predicting t."""
    window = prefix.copy()
    predicted = []
    for t in range(K):
        step = forecast(model, window)[:, 0]
        predicted.append(step)
        next_state = step if truth is None else truth[:, t]
        window = np.concatenate((window[:, 1:], next_state[:, None]), axis=1)
    return np.stack(predicted, axis=1)


def paired_metrics(model, policy, objective, runs):
    history, future = runs[:, :K], runs[:, K:]
    x, truth = history[:, :, :DIM], future[:, :, :DIM]
    _, initial = incumbent(history)
    predictions = forecast(model, x)
    recursive = rollout(model, x)
    teacher = rollout(model, x, truth)
    mean = x[:, -10:].mean(1)
    proposal = propose(policy, history)
    ids = history[:, :, -1].argsort(1)[:, :10]
    elite_mean = x[np.arange(len(x))[:, None], ids].mean(1)
    metrics = {}
    for key, states in dict(direct=predictions, recursive=recursive, teacher=teacher,
                            last=x[:, -1:], mean10=mean[:, None]).items():
        metrics["mse_" + key] = np.mean((states-truth)**2, axis=(1, 2))
    # Verify the archive and evaluator agree. These calls are for auditing only.
    np.testing.assert_allclose(score(objective, runs[:, [0, K-1, -1], :DIM]),
                               runs[:, [0, K-1, -1], -1], rtol=1e-8, atol=1e-7)
    values = dict(initial=initial,
                  original50=history_min(runs, K+K//POP),
                  original500=history_min(runs, 2*K),
                  direct50=score(objective, predictions).min(1),
                  recursive50=score(objective, recursive).min(1),
                  mean1=score(objective, mean),
                  learned1=score(objective, proposal),
                  elite1=score(objective, elite_mean))
    for label, center in [("hybrid", predictions.mean(1)), ("control", mean),
                          ("learned", proposal), ("elite", elite_mean)]:
        for budget in (50, 500):
            _, values[f"{label}{budget}"] = refine(objective, history, center, budget)
    # Only the evaluator sees the optimum. Preserve the observed best for all methods.
    for name, result in values.items():
        metrics["gap_" + name] = np.maximum(0, np.minimum(initial, result)-objective.optimum.y)
    return metrics


def history_min(runs, end):
    return runs[:, :end, -1].min(1)


def evaluate(args):
    policy = EliteTransformer()
    policy.load_state_dict(torch.load(args.models / "elite.pt", map_location="cpu", weights_only=True))
    policy.eval()
    with args.output.open("w", newline="") as stream:
        writer = None
        for algo in args.algorithms:
            model, saved = load_model(args.models / f"{algo}.pt")
            for name in saved["files"]:
                fid = int(name.split("_")[1])
                data = np.load(args.cache / name, mmap_mode="r")
                if args.count < 1 or args.count > data.shape[1]:
                    raise ValueError("Invalid run count")
                for instance in args.instances:
                    runs = data[instance-1, :args.count]
                    objective = ioh.get_problem(fid, instance, DIM)
                    metrics = paired_metrics(model, policy, objective, runs)
                    if writer is None:
                        writer = csv.writer(stream)
                        writer.writerow(["algorithm", "function", "instance", "run", *metrics])
                    for r, values in enumerate(zip(*metrics.values()), 1):
                        writer.writerow([algo, fid, instance, r, *values])
                    stream.flush()
                print(algo, fid, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("checkpoints"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--instances", type=int, nargs="+", choices=(8, 9, 10), default=[9, 10])
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=ALGORITHMS)
    torch.set_num_threads(1)
    evaluate(parser.parse_args())
