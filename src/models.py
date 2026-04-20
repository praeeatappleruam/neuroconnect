"""PyTorch MLP for functional connectivity classification."""
from __future__ import annotations

import torch
import torch.nn as nn


class FC_MLP(nn.Module):
    """Small MLP: input -> 256 -> 64 -> 1 logit. ReLU + dropout."""

    def __init__(self, in_dim: int, hidden1: int = 256, hidden2: int = 64, p_drop: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
