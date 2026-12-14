"""Exploratory continuation with a learned proposal at every evaluation."""
import argparse
from pathlib import Path

import ioh
import numpy as np
import pandas as pd
import torch

from .data import DIM, K
from .policy import EliteTransformer, propose
from .search import feedback_search


def elite_mean(memory):
    ids = memory[:, :, -1].argsort(1)[:, :10]
    return memory[np.arange(len(memory))[:, None], ids, :-1].mean(1)


def experiment(results, cache, weights, extended=False):
    policy = EliteTransformer()
    policy.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    policy.eval()
    table = pd.read_csv(results)
    for (algo, fid, instance), group in table.groupby(["algorithm", "function", "instance"]):
        data = np.load(cache / f"{algo}_{fid}_100.npy", mmap_mode="r")
        runs = data[instance-1, group.run.to_numpy()-1, :K]
        if extended:
            f = ioh.get_problem(int(fid), int(instance), DIM)
            _, values, counts = feedback_search(f, runs, lambda h: propose(policy, h),
                                                500, early_stop=True, min_calls=K)
            if f.state.evaluations != counts.sum():
                raise RuntimeError("Incorrect extended evaluation count")
            table.loc[group.index, "policy500"] = np.maximum(0, values - f.optimum.y)
            table.loc[group.index, "calls"] = counts
            print(algo, fid, instance, counts.mean(), flush=True)
            continue
        for name, suggest in [("policy", lambda h: propose(policy, h)), ("average", elite_mean)]:
            f = ioh.get_problem(int(fid), int(instance), DIM)
            _, values = feedback_search(f, runs, suggest, K)
            if f.state.evaluations != len(runs)*K:
                raise RuntimeError("Incorrect evaluation count")
            table.loc[group.index, name] = np.maximum(0, values - f.optimum.y)
        if instance == 10:
            print(algo, fid, flush=True)
    fields = ["policy500", "calls"] if extended else ["policy", "average"]
    return table[["algorithm", "function", "instance", "run", "gap_original50",
                  "gap_original500", "gap_initial", *fields]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results.csv"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/elite.pt"))
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = "extended.csv" if args.extended else "feedback.csv"
    experiment(args.results, args.cache, args.weights, args.extended).to_csv(output, index=False)
