"""Read raw generation winners. Never use the Optimum row as an input."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ALGORITHMS = ("DE", "PSO", "ES", "CMAES")
K = 50
DIM = 10
POP = 10


def archive_path(root, algo, fid):
    return root / algo.lower() / f"{algo}_{fid}_2" / "all_results.zip"


def read_run(raw):
    lines = raw.splitlines()
    if not lines[1].startswith(b"Optimum,"):
        raise ValueError("Missing metadata row")
    data = np.loadtxt(lines[2:2 + 2*K], delimiter=",")
    if data.shape != (2*K, DIM+2) or not np.isfinite(data).all():
        raise ValueError("Expected 100 finite rows with 10 coordinates")
    if not np.array_equal(data[:, 0], np.arange(1, 2*K+1)*POP):
        raise ValueError("Inconsistent evaluation budget")
    return data[:, 1:]


def prepare(root, cache, algo, fid, runs):
    archive = archive_path(root, algo, fid)
    if not archive.exists():
        print("Missing", archive, flush=True)
        return
    out = cache / f"{algo}_{fid}_{runs}.npy"
    if out.exists() and out.stat().st_mtime >= archive.stat().st_mtime:
        return
    with ZipFile(archive) as source:
        values = np.empty((10, runs, 2*K, DIM+1))
        for instance in range(1, 11):
            for run in range(1, runs+1):
                name = f"problem_{fid}_instance_{instance}_run_{run}.csv"
                values[instance-1, run-1] = read_run(source.read(name))
    temporary = out.with_suffix(".tmp.npy")
    np.save(temporary, values)
    temporary.replace(out)
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--runs", type=int, default=100, choices=range(1, 101))
    parser.add_argument("--functions", type=int, nargs="+", default=range(1, 25))
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    for problem in args.functions:
        for algorithm in ALGORITHMS:
            prepare(args.root, args.cache, algorithm, problem, args.runs)
