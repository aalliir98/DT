"""One model per optimizer. No optimization objective or optimum is needed."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import ALGORITHMS, K
from .model import TrajectoryTransformer


def load_split(paths, indices):
    blocks = [np.load(p, mmap_mode="r")[indices, :, :, :10].reshape(-1, 2*K, 10)
              for p in paths]
    return torch.from_numpy(np.concatenate(blocks).astype(np.float32))


def window_loss(model, runs, starts):
    time = starts[:, None] + torch.arange(K, device=runs.device)
    batch = torch.arange(len(runs), device=runs.device)[:, None]
    history = runs[batch, time]
    valid = time + K < 2*K
    target = runs[batch, (time + K).clamp_max(2*K-1)]
    scale = history.var(dim=1, unbiased=False).mean(1).clamp_min(1e-10)
    error = (model(history) - target).square().mean(-1)
    return ((error * valid).sum(1) / valid.sum(1) / scale).mean()


def train(args, algo):
    torch.manual_seed(args.seed)
    paths = sorted(args.cache.glob(f"{algo}_*_{args.runs}.npy"))
    if not paths:
        raise FileNotFoundError(f"No data for {algo}")
    train_data = load_split(paths, slice(0, 7))
    validation = load_split(paths, slice(7, 8))
    model = TrajectoryTransformer().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    best = float("inf")
    log = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        for idx in torch.randperm(len(train_data)).split(128):
            starts = torch.randint(K, (len(idx),))
            starts[::2] = 0
            optimizer.zero_grad()
            loss = window_loss(model, train_data[idx].to(args.device), starts.to(args.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            score = sum(window_loss(model, x.to(args.device), torch.zeros(
                len(x), dtype=torch.long, device=args.device)).item()*len(x)
                        for x in validation.split(128)) / len(validation)
        log.append(dict(epoch=epoch+1, train=total/len(train_data), validation=score))
        print(algo, log[-1], flush=True)
        if score < best:
            best = score
            torch.save(dict(model=model.state_dict(), epoch=epoch+1, seed=args.seed,
                            files=[p.name for p in paths]), args.out / f"{algo}.pt")
        (args.out / f"{algo}.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=ALGORITHMS)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    for name in args.algorithms:
        train(args, name)
