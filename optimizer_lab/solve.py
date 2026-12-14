"""Continue a single run without access to the original optimizer or its future."""
import argparse
import json
from pathlib import Path

import ioh
import numpy as np
import torch

from .data import ALGORITHMS, DIM, K, POP
from .evaluate import forecast, load_model, rollout
from .policy import EliteTransformer, propose
from .search import feedback_search, incumbent, refine, score


def solve(history, objective, models, algorithm, mode, budget):
    """Minimize a vectorized objective given 50 (position, fitness) rows."""
    history = np.asarray(history, dtype=float)
    if history.shape != (K, DIM+1) or not np.isfinite(history).all():
        raise ValueError("Provide 50 observed 10-D winners and their fitnesses")
    if budget <= 0:
        raise ValueError("Budget must be positive")
    observed = history[None]
    x, y = incumbent(observed)
    if mode in ("learned", "feedback"):
        policy = EliteTransformer()
        policy.load_state_dict(torch.load(models / "elite.pt", weights_only=True, map_location="cpu"))
        policy.eval()
        if mode == "feedback":
            solution, cost = feedback_search(objective, observed, lambda h: propose(policy, h), budget)
        else:
            solution, cost = refine(objective, observed, propose(policy, observed), budget)
        return solution[0], float(cost[0])
    if mode not in ("direct", "recursive") or budget > K:
        raise ValueError("State-only modes accept 1 to 50 proposals")
    model, _ = load_model(models / f"{algorithm}.pt")
    method = forecast if mode == "direct" else rollout
    candidates = method(model, observed[:, :, :DIM])[0, :budget]
    costs = score(objective, candidates)
    idx = costs.argmin()
    if costs[idx] < y[0]:
        return candidates[idx], float(costs[idx])
    return x[0], float(y[0])


def read_prefix(path):
    with path.open(encoding="utf-8-sig") as file:
        next(file)
        if not next(file).startswith("Optimum,"):
            raise ValueError("Expected archive format")
        rows = np.loadtxt([next(file) for _ in range(K)], delimiter=",")
    if not np.array_equal(rows[:, 0], np.arange(1, K+1)*POP):
        raise ValueError("Invalid NFE sequence")
    return rows[:, 1:]


def random_prefix(objective, seed):
    points = np.random.default_rng(seed).uniform(-5., 5., (K, DIM))
    return np.column_stack((points, score(objective, points)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, nargs="?")
    parser.add_argument("--cold-start", action="store_true")
    parser.add_argument("--seed", type=int, default=314)
    parser.add_argument("--models", type=Path, default=Path("checkpoints"))
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    parser.add_argument("--function", type=int, required=True)
    parser.add_argument("--instance", type=int, required=True)
    parser.add_argument("--mode", choices=("direct", "recursive", "learned", "feedback"), default="direct")
    parser.add_argument("--budget", type=int, default=50)
    args = parser.parse_args()
    torch.set_num_threads(1)
    problem = ioh.get_problem(args.function, args.instance, DIM)
    if args.cold_start == (args.csv is not None):
        parser.error("Choose either an archive CSV or --cold-start")
    if args.mode in ("direct", "recursive") and not args.algorithm:
        parser.error("Specify the optimizer to imitate with --algorithm")
    prefix = random_prefix(problem, args.seed) if args.cold_start else read_prefix(args.csv)
    before = problem.state.evaluations
    point, value = solve(prefix, problem, args.models, args.algorithm, args.mode, args.budget)
    print(json.dumps(dict(prefix_cost=float(prefix[:, -1].min()), best_cost=value,
                          point=point.tolist(), extra_evaluations=problem.state.evaluations-before,
                          total_evaluations=(before or K*POP)+problem.state.evaluations-before)))
