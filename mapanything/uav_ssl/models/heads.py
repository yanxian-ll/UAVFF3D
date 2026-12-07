"""Small projection/prototype heads used by SSL objectives."""

from __future__ import annotations

import torch
from torch import nn


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PrototypeHead(nn.Module):
    def __init__(self, in_dim: int, num_prototypes: int) -> None:
        super().__init__()
        self.prototypes = nn.Linear(in_dim, num_prototypes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prototypes(x)
