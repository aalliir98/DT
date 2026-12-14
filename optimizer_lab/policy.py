"""Feedback-aware extension: imitate the best future point, not the mean path."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import K, DIM


@torch.inference_mode()
def propose(model, history):
    centered = history.copy()
    centered[:, :, -1] -= centered[:, :, -1].min(1, keepdims=True)
    return model(torch.tensor(centered, dtype=torch.float32)).double().numpy()


class EliteTransformer(nn.Module):
    """Learn signed weights for displacements from the best observed point."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(4, 24)
        self.rank = nn.Parameter(torch.randn(10, 24) * .1)
        layer = nn.TransformerEncoderLayer(24, 2, 48, .05, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1)
        self.weight = nn.Linear(24, 1)

    def forward(self, history):
        y = history[:, :, -1]
        idx = y.argsort(1)[:, :10]
        elite = history[torch.arange(len(history), device=y.device)[:, None], idx]
        base = elite[:, :1, :DIM]
        delta = elite[:, :, :DIM] - base
        length = delta.norm(dim=2)
        scale = length.mean(1, keepdim=True).clamp_min(1e-10)
        gap = elite[:, :, -1] - elite[:, :1, -1]
        features = torch.stack([
            idx.float() / K, length / scale, gap / gap.mean(1, keepdim=True).clamp_min(1e-10),
            (delta * delta.mean(1, keepdim=True)).sum(2) / scale.square()
        ], dim=2)
        tokens = self.encoder(self.embed(features) + self.rank)
        weights = self.weight(tokens).tanh() / 4
        return base[:, 0] + (weights * delta).sum(1)


def examples(cache, split):
    blocks = []
    for path in sorted(cache.glob("*_100.npy")):
        data = np.load(path, mmap_mode="r")[split].reshape(-1, 2*K, DIM+1)
        h = data[:, :K].copy()
        # Subtract fitness offset in float64 before conversion.
        h[:, :, -1] -= h[:, :, -1].min(1, keepdims=True)
        best = data[np.arange(len(data)), K + data[:, K:, -1].argmin(1)]
        blocks.append(np.concatenate([h, best[:, None]], 1).astype(np.float32))
    return torch.from_numpy(np.concatenate(blocks))


def error(model, batch):
    history, target = batch[:, :K], batch[:, K, :DIM]
    scale = history[:, :, :DIM].var(1).mean(1).clamp_min(1e-10)
    return torch.log1p((model(history)-target).square().mean(1) / scale).mean()


def train(cache, output):
    torch.manual_seed(42)
    model = EliteTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    training = examples(cache, slice(0, 7))
    validation = examples(cache, slice(7, 8))
    best = float("inf")
    for epoch in range(5):
        model.train()
        for ids in torch.randperm(len(training)).split(256):
            optimizer.zero_grad()
            loss = error(model, training[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            metric = sum(error(model, b).item()*len(b) for b in validation.split(256))/len(validation)
        print(epoch+1, metric, flush=True)
        if metric < best:
            best = metric
            torch.save(model.state_dict(), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/elite.pt"))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    train(args.cache, args.output)
