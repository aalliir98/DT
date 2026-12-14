"""Derivative-free search. All objective calls after the handoff count."""
import numpy as np

from .data import DIM


def score(objective, points):
    flat = np.asarray(points, dtype=np.float64).reshape(-1, DIM)
    values = np.asarray(objective(flat), dtype=float).reshape(points.shape[:-1])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite objective")
    return values


def incumbent(history):
    rows = np.arange(len(history))
    best = history[rows, history[:, :, -1].argmin(1)]
    return best[:, :-1].copy(), best[:, -1].copy()


def feedback_search(objective, history, suggest, budget, *, early_stop=False, min_calls=1):
    """Keep the best observed 50 points. Each proposal costs exactly one call."""
    if not 1 <= min_calls <= budget:
        raise ValueError("Expected 1 <= min_calls <= budget")
    memory = history.copy()
    active = np.arange(len(memory))
    calls = np.zeros(len(memory), dtype=int)
    for step in range(1, budget+1):
        current = memory[active]
        rows = np.arange(len(current))
        trial = suggest(current)
        cost = score(objective, trial)
        calls[active] += 1
        worst = current[:, :, -1].argmax(1)
        accept = cost < current[rows, worst, -1]
        # Keep chronological order for the time feature in the learned policy.
        index = np.arange(memory.shape[1])[None, :]
        shifted = np.minimum(index + (index >= worst[:, None]), memory.shape[1]-1)
        updated = current[rows[:, None], shifted]
        updated[:, -1, :-1] = trial
        updated[:, -1, -1] = cost
        memory[active[accept]] = updated[accept]
        if early_stop and step >= min_calls:
            # A rejected deterministic proposal leaves the entire state unchanged.
            active = active[accept]
            if not len(active):
                break
    if early_stop:
        return *incumbent(memory), calls
    return incumbent(memory)


def refine(objective, history, proposal, budget):
    """Batched diagonal quadratic search, one independent incumbent per run.

    The first query tests a proposed center. Each full sweep probes both
    signs of every axis, then tests a bounded interpolation step. The radius
    shrinks on failure. A partial final sweep uses exactly the remaining calls.
    """
    if budget < 1:
        raise ValueError("Positive budget required")
    x, y = incumbent(history)
    radius = history[:, -10:, :-1].std(axis=1).mean(1).clip(1e-6, 1)
    directions = np.concatenate([np.eye(DIM), -np.eye(DIM)])

    def accept(points, costs):
        idx = costs.argmin(1)
        rows = np.arange(len(x))
        better = costs[rows, idx] < y
        y[better] = costs[rows, idx][better]
        x[better] = points[rows, idx][better]
        return better

    accept(proposal[:, None], score(objective, proposal)[:, None])
    used = 1
    while used < budget:
        probes = x[:, None] + directions[None, :budget-used] * radius[:, None, None]
        values = score(objective, probes)
        used += probes.shape[1]
        if used < budget:
            plus, minus = np.split(values, 2, axis=1)
            curvature = plus + minus - 2*y[:, None]
            slope = (minus - plus) / 2
            step = np.divide(slope, curvature, out=np.sign(slope), where=curvature > 1e-14)
            trial = x + radius[:, None] * step.clip(-1, 1)
            probes = np.concatenate([probes, trial[:, None]], axis=1)
            values = np.column_stack([values, score(objective, trial)])
            used += 1
        success = accept(probes, values)
        radius *= np.where(success, 1., .5)
    return x, y
