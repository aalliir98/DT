"""Learn a distribution over past generation winners for each forecast horizon."""
import torch
from torch import nn

from .data import DIM, K


class TrajectoryTransformer(nn.Module):
    def __init__(self, width=24, heads=2, depth=1, dropout=0.1):
        super().__init__()
        self.patch = 5
        self.input = nn.Linear(DIM * self.patch, width)
        self.position = nn.Parameter(torch.randn(K // self.patch, width) * 0.1)
        layer = nn.TransformerEncoderLayer(
            width, heads, width * 2, dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.pool = nn.Linear(width, K * self.patch)
        self.recency = nn.Parameter(torch.linspace(-4, 0, K))

    def forward(self, history):
        # The whole input is already observed. No forecast target enters attention.
        center = history[:, -1:]
        delta = history - center
        scale = delta.square().mean((1, 2), keepdim=True).clamp_min(1e-14).sqrt()
        patches = (delta / scale).reshape(len(history), K // self.patch, -1)
        tokens = self.input(patches) + self.position
        logits = self.pool(self.encoder(tokens)).reshape(-1, K, K).transpose(1, 2)
        weights = (logits + self.recency).softmax(-1)
        return center + weights @ delta
