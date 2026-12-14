"""A standalone multi-step benchmark for best-of-generation CSV trajectories."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

HISTORY, HORIZON = 50, 5


def load_runs(folder, instances, count):
    runs = []
    for instance in instances:
        for run in range(1, count + 1):
            path = folder / f"problem_1_instance_{instance}_run_{run}.csv"
            # Skip both the header and the known optimum. Fitness is observable.
            rows = np.loadtxt(path, delimiter=",", skiprows=2, dtype=np.float32)
            if (rows.shape != (200, 12) or not np.isfinite(rows).all()
                    or not np.all(np.diff(rows[:, 0]) > 0)):
                raise ValueError(f"Unexpected trajectory: {path}")
            runs.append(rows[:, 1:])
    return torch.from_numpy(np.stack(runs))


def windows(runs):
    # Keep whole instances together before constructing overlapping windows.
    blocks = runs.unfold(1, HISTORY + HORIZON, 10).transpose(-1, -2).flatten(0, 1)
    return blocks[:, :HISTORY], blocks[:, HISTORY:, :-1]


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(11, 32)
        self.position = nn.Embedding(HISTORY, 32)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(32, 4, 64, dropout=.1, batch_first=True), 1)
        self.head = nn.Linear(32, HORIZON * 10)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, history):
        last = history[:, -1:, :]
        # Local coordinates remove instance-specific shifts in fitness and position.
        tokens = self.embed(history - last) + self.position.weight
        summary = self.encoder(tokens)[:, -1]
        return last[:, :, :-1] + self.head(summary).reshape(-1, HORIZON, 10)


def benchmark(folder, count, epochs):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x, y = windows(load_runs(folder, range(1, 9), count))
    test, target = windows(load_runs(folder, (9, 10), count))
    model = Forecaster()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        predictions = torch.cat([model(part) for part in test.split(64)])
        for label, estimate in (
            ("Persistence", test[:, -1:, :-1]),
            ("Mean 5", test[:, -5:, :-1].mean(1, keepdim=True)),
            ("Mean 10", test[:, -10:, :-1].mean(1, keepdim=True)),
            ("Transformer", predictions),
        ):
            errors = (target - estimate).square()
            print(label, "MSE", round(errors.mean().item(), 6),
                  "per horizon", errors.mean((0, 2)).numpy().round(5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--runs", type=int, default=10, choices=range(1, 101))
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    benchmark(args.folder, args.runs, args.epochs)
