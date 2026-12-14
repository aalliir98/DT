"""Produce paired statistics without averaging raw objective scales across functions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-8
PAIRS = [
    ("direct50", "original50"), ("recursive50", "original50"),
    ("direct50", "original500"), ("recursive50", "original500"),
    ("direct50", "initial"), ("learned1", "elite1"),
    ("learned50", "original50"), ("learned500", "original500"),
    ("learned50", "elite50"), ("learned500", "elite500"),
    ("learned500", "control500"), ("hybrid500", "original500"),
    ("hybrid500", "control500"), ("learned500", "hybrid500"),
]


def summarize(data, pairs=PAIRS):
    keys = ["algorithm", "function", "instance", "run"]
    if data.duplicated(keys).any() or not np.isfinite(data.drop(columns="algorithm")).all().all():
        raise ValueError("Duplicate or invalid observations")
    records = []
    for group, rows in data.groupby("algorithm"):
        for left, right in pairs:
            a, b = rows["gap_"+left], rows["gap_"+right]
            delta = a-b
            win = int((delta < -TOL).sum())
            loss = int((delta > TOL).sum())
            ratio = (a+TOL)/(b+TOL)
            function_ratio = ratio.groupby(rows.function).median()
            records.append(dict(algorithm=group, method=left, reference=right, n=len(rows),
                                wins=win, ties=len(rows)-win-loss, losses=loss,
                                median_ratio=ratio.median(),
                                better_functions=int((function_ratio < 1-1e-6).sum()),
                                functions=len(function_ratio)))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, default=Path("results.csv"), nargs="?")
    path = parser.parse_args().results
    data = pd.read_csv(path)
    summarize(data).to_csv(path.with_name("comparisons.csv"), index=False)
    if path.with_name("feedback.csv").exists() and path.with_name("extended.csv").exists():
        keys = ["algorithm", "function", "instance", "run"]
        for filename, names in [
                ("feedback.csv", ["policy", "average"]), ("extended.csv", ["policy500", "calls"])]:
            extra = pd.read_csv(path.with_name(filename))
            if len(extra) != len(data):
                raise ValueError(f"{filename} and main results cover different run counts")
            data = data.merge(extra[keys + names], on=keys, how="left", validate="one_to_one")
        data.rename(columns={key: "gap_"+key for key in ["policy", "average", "policy500"]},
                    inplace=True)
        pairs = [("policy", ref) for ref in ["initial", "average", "original50", "direct50"]]
        pairs += [("policy500", "original500"), ("policy500", "policy")]
        summarize(data, pairs).to_csv(path.with_name("feedback_comparisons.csv"), index=False)
    data.groupby("algorithm")[list(data.filter(like="mse_"))].agg(["mean", "median", "std"]).to_csv(
        path.with_name("trajectory.csv"))
    data.groupby(["algorithm", "function"]).median(numeric_only=True).drop(
        columns=["run", "instance"]).to_csv(path.with_name("functions.csv"))
