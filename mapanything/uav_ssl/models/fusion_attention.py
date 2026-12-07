"""Optional learned provenance fusion block for later ablations."""

from __future__ import annotations

import torch
from torch import nn


class ProvenanceAttentionFusion(nn.Module):
    def __init__(self, feat_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(feat_dim + 1, feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, feats: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        logits = self.score(torch.cat([feats, weights[..., None]], dim=-1)).squeeze(-1)
        alpha = torch.softmax(logits, dim=-1)
        return torch.sum(feats * alpha[..., None], dim=-2)
