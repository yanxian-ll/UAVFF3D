"""LAM3C-inspired robustness regularizers."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def noise_consistency_loss(feat_a: torch.Tensor, feat_b: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(feat_a, feat_b, dim=-1).mean()


def boundary_aware_laplacian_loss(
    coord: torch.Tensor,
    feat: torch.Tensor,
    normal: torch.Tensor | None = None,
    color: torch.Tensor | None = None,
    k: int = 8,
    sigma_x: float = 0.1,
    sigma_n: float = 0.5,
    sigma_c: float = 0.2,
) -> torch.Tensor:
    if coord.shape[0] <= 1:
        return feat.sum() * 0.0
    d = torch.cdist(coord.float(), coord.float())
    nn = torch.topk(d, k=min(k + 1, coord.shape[0]), largest=False).indices[:, 1:]
    src = torch.arange(coord.shape[0], device=coord.device)[:, None].expand_as(nn)
    w = torch.exp(-(d[src, nn] ** 2) / max(sigma_x**2, 1e-8))
    if normal is not None:
        nd = torch.linalg.norm(normal[src] - normal[nn], dim=-1)
        w = w * torch.exp(-(nd**2) / max(sigma_n**2, 1e-8))
    if color is not None:
        cd = torch.linalg.norm(color[src] - color[nn], dim=-1)
        w = w * torch.exp(-(cd**2) / max(sigma_c**2, 1e-8))
    fd = torch.linalg.norm(feat[src] - feat[nn], dim=-1)
    return (w * fd).sum() / w.sum().clamp_min(1e-8)
