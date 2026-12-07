"""Canonical point-cloud crop and mask builders."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mapanything.uav_ssl.datasets.point_record import CanonicalCloud


@dataclass
class SonataView:
    coord: torch.Tensor
    feat: torch.Tensor
    indices: torch.Tensor
    mask: torch.Tensor
    view_type: str


def random_spatial_crop(
    cloud: CanonicalCloud,
    num_points: int,
    mask_ratio: float = 0.0,
    generator: torch.Generator | None = None,
    view_type: str = "global",
) -> SonataView:
    n = len(cloud)
    if n == 0:
        empty = cloud.xyz.new_empty((0,))
        return SonataView(cloud.xyz, cloud.rgb, empty.long(), empty.bool(), view_type)
    num_points = min(int(num_points), n)
    seed_idx = torch.randint(n, (1,), device=cloud.xyz.device, generator=generator)
    center = cloud.xyz[seed_idx]
    dist = torch.linalg.norm(cloud.xyz - center, dim=-1)
    indices = torch.argsort(dist)[:num_points]
    mask = torch.zeros(num_points, device=cloud.xyz.device, dtype=torch.bool)
    if mask_ratio > 0:
        mask_count = min(num_points, int(round(num_points * mask_ratio)))
        perm = torch.randperm(num_points, device=cloud.xyz.device, generator=generator)
        mask[perm[:mask_count]] = True
    return SonataView(
        coord=cloud.xyz[indices],
        feat=cloud.rgb[indices],
        indices=indices,
        mask=mask,
        view_type=view_type,
    )


def build_sonata_views(
    cloud: CanonicalCloud,
    global_points: int = 8192,
    local_points: int = 2048,
    num_global: int = 2,
    num_local: int = 4,
    num_masked_global: int = 2,
    mask_ratio: float = 0.4,
    generator: torch.Generator | None = None,
) -> list[SonataView]:
    views: list[SonataView] = []
    for _ in range(num_global):
        views.append(random_spatial_crop(cloud, global_points, 0.0, generator, "global"))
    for _ in range(num_local):
        views.append(random_spatial_crop(cloud, local_points, 0.0, generator, "local"))
    for _ in range(num_masked_global):
        views.append(random_spatial_crop(cloud, global_points, mask_ratio, generator, "masked_global"))
    return views
