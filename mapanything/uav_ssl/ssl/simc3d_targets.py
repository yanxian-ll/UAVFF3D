"""Simple SimC3D-style 2D position targets."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mapanything.uav_ssl.datasets.point_record import CanonicalCloud, Pointmap


@dataclass
class CanonicalPositionTarget:
    target: torch.Tensor
    valid: torch.Tensor
    weight: torch.Tensor
    image_size: tuple[int, int] | None = None


def normalized_2d_position_target(pixel_xy: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    height, width = image_size
    scale = torch.tensor([max(width - 1, 1), max(height - 1, 1)], device=pixel_xy.device, dtype=pixel_xy.dtype)
    return pixel_xy / scale


def build_canonical_position_target(
    cloud: CanonicalCloud,
    pointmaps: list[Pointmap],
    image_size: tuple[int, int] | None = None,
    tracked_only: bool = True,
) -> CanonicalPositionTarget:
    device = cloud.xyz.device
    target = torch.zeros((len(cloud), 2), device=device, dtype=cloud.xyz.dtype)
    valid = torch.zeros(len(cloud), dtype=torch.bool, device=device)
    weight_out = torch.zeros(len(cloud), dtype=cloud.xyz.dtype, device=device)
    if image_size is None:
        max_xy = []
        for p in pointmaps:
            if len(p):
                max_xy.append(p.pixel_xy.max(dim=0).values)
        if not max_xy:
            image_size = (1, 1)
        else:
            xy = torch.stack(max_xy).max(dim=0).values
            image_size = (int(xy[1].item()) + 1, int(xy[0].item()) + 1)
    for cid, provenance in enumerate(cloud.canonical_to_obs):
        if tracked_only and len(provenance) < 2:
            continue
        pixels = []
        weights = []
        for _view_id, pixel, _obs_id, weight in provenance:
            pixels.append(torch.tensor(pixel, device=device, dtype=target.dtype))
            weights.append(float(weight))
        if not pixels:
            continue
        p = torch.stack(pixels)
        w = torch.tensor(weights, device=device, dtype=target.dtype).clamp_min(1e-8)
        target[cid] = normalized_2d_position_target((p * w[:, None]).sum(dim=0) / w.sum(), image_size)
        valid[cid] = True
        weight_out[cid] = w.mean()
    return CanonicalPositionTarget(target=target, valid=valid, weight=weight_out, image_size=image_size)


def canonical_position_smooth_l1_loss(
    pred: torch.Tensor,
    target: CanonicalPositionTarget,
    min_weight: float = 0.0,
    beta: float = 0.05,
) -> torch.Tensor:
    valid = target.valid.to(device=pred.device) & (target.weight.to(device=pred.device) > min_weight)
    if not torch.any(valid):
        return pred.sum() * 0.0
    loss = F.smooth_l1_loss(pred[valid], target.target.to(pred.device).detach()[valid], reduction="none", beta=beta).mean(dim=-1)
    weights = target.weight.to(device=pred.device, dtype=pred.dtype)[valid]
    return (loss * weights).sum() / weights.sum().clamp_min(1e-8)


def position_target_loss(pred: torch.Tensor, pixel_xy: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    return F.smooth_l1_loss(pred, normalized_2d_position_target(pixel_xy, image_size).detach())
