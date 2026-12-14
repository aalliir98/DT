"""Optional fresh BBOB logs. Archived trajectories do not require Nevergrad."""
import argparse
import csv
from io import StringIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import ioh
import numpy as np

from .data import ALGORITHMS, DIM, K, POP, archive_path


def run(optimizer, objective):
    """Observe every member, record one winner per batch (not the incumbent)."""
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["NFE", *(f"Variable_{d+1}" for d in range(DIM)), "Fitness"])
    writer.writerow(["Optimum", *objective.optimum.x, objective.optimum.y])
    for step in range(1, 2*K+1):
        batch = [optimizer.ask() for _ in range(POP)]
        points = np.stack([candidate.value for candidate in batch])
        values = np.asarray(objective(points))
        if not np.isfinite(values).all():
            raise ValueError("Non-finite objective")
        for candidate, value in zip(batch, values):
            optimizer.tell(candidate, float(value))
        best = values.argmin()
        writer.writerow([step*POP, *points[best], values[best]])
    return buffer.getvalue()


def make_optimizer(algorithm, seed):
    import nevergrad as ng

    factory = {
        "DE": ng.optimizers.DifferentialEvolution,
        "PSO": ng.optimizers.ConfPSO,
        "ES": ng.families.EvolutionStrategy,
        "CMAES": ng.families.ParametrizedCMA,
    }[algorithm]
    parameter = ng.p.Array(shape=(DIM,))
    parameter.random_state.seed(seed)
    return factory(popsize=POP)(parametrization=parameter, budget=2*K*POP, num_workers=POP)


def generate(root, algo, fid, runs):
    archive = archive_path(root, algo, fid)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise FileExistsError(archive)
    temporary = archive.with_suffix(".partial")
    with ZipFile(temporary, "x", compression=ZIP_DEFLATED) as out:
        for i in range(1, 11):
            for r in range(1, runs+1):
                seed = int(np.random.SeedSequence([42, fid, i, r]).generate_state(1)[0])
                optimizer = make_optimizer(algo, seed)
                text = run(optimizer, ioh.get_problem(fid, i, DIM))
                out.writestr(f"problem_{fid}_instance_{i}_run_{r}.csv", text)
    temporary.rename(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--function", type=int, choices=range(1, 25), required=True)
    parser.add_argument("--runs", type=int, choices=range(1, 101), default=100)
    args = parser.parse_args()
    generate(args.root, args.algorithm, args.function, args.runs)
