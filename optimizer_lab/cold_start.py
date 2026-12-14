"""Can a policy trained on optimizer trajectories search from random points?"""
from pathlib import Path

import ioh
import numpy as np
import pandas as pd
import torch

from .data import K, DIM
from .feedback import elite_mean
from .policy import EliteTransformer, propose
from .search import feedback_search, score


def benchmark(folder, weights):
    policy = EliteTransformer()
    policy.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    policy.eval()
    frames = []
    for fid in range(1, 25):
        for instance in (9, 10):
            rng = np.random.default_rng([314, fid, instance])
            objective = ioh.get_problem(fid, instance, DIM)
            # All three methods start with exactly the same 50 random observations.
            points = rng.uniform(-5., 5., (100, 2*K, DIM))
            initial = points[:, :K]
            values = score(objective, initial)
            memory = np.dstack((initial, values))
            costs = {"initial": values.min(1)}
            costs["random"] = np.minimum(costs["initial"], score(objective, points[:, K:]).min(1))
            for name, suggestion in [("policy", lambda h: propose(policy, h)), ("mean", elite_mean)]:
                _, costs[name] = feedback_search(objective, memory, suggestion, K)
            if objective.state.evaluations != 100*4*K:
                raise RuntimeError("Incorrect cold-start budget")
            # Archive comparisons have the same total cost but different initial samples.
            for path in sorted(folder.glob(f"*_{fid}_100.npy")):
                data = np.load(path, mmap_mode="r")
                costs[path.stem.split("_")[0]] = data[instance-1, :, :10, -1].min(1)
            gaps = {name: np.maximum(0, y-objective.optimum.y) for name, y in costs.items()}
            frames.append(pd.DataFrame(dict(function=fid, instance=instance, run=np.arange(1, 101),
                                            **gaps)))
        print(fid, flush=True)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    benchmark(Path("cache"), Path("checkpoints/elite.pt")).to_csv("cold_start.csv", index=False)
