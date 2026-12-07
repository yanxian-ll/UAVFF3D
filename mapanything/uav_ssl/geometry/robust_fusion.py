"""Canonical point fusion with provenance maps."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mapanything.uav_ssl.datasets.point_record import CanonicalCloud, Pointmap
from mapanything.uav_ssl.geometry.track_builder import Track


@dataclass
class FusionConfig:
    singleton_conf_min: float = 0.5
    include_singletons: bool = True
    trim_quantile: float = 0.9


def _obs_lookup(pointmaps: list[Pointmap]) -> dict[int, dict[str, object]]:
    merged = Pointmap.concat(pointmaps)
    lookup: dict[int, dict[str, object]] = {}
    for idx in range(len(merged)):
        obs_id = int(merged.obs_id[idx].item())
        lookup[obs_id] = {
            "view_id": int(merged.view_id[idx].item()),
            "xyz": merged.xyz[idx],
            "rgb": merged.rgb[idx],
            "pixel_xy": merged.pixel_xy[idx],
            "confidence": float(merged.confidence[idx].item()),
        }
    return lookup


def _obs_weight(track: Track, obs_id: int) -> float:
    incident = [
        weight
        for pair, weight in track.edge_weights.items()
        if obs_id in pair
    ]
    return float(sum(incident) / max(len(incident), 1)) if incident else track.mean_weight


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.clamp_min(1e-8)
    return (values * weights[:, None]).sum(dim=0) / weights.sum()


def fuse_tracks_to_canonical(
    tracks: list[Track],
    pointmaps: list[Pointmap],
    cfg: FusionConfig | None = None,
) -> CanonicalCloud:
    cfg = cfg or FusionConfig()
    lookup = _obs_lookup(pointmaps)
    used_obs: set[int] = set()
    xyz_items: list[torch.Tensor] = []
    rgb_items: list[torch.Tensor] = []
    conf_items: list[float] = []
    support_items: list[int] = []
    residual_items: list[float] = []
    canonical_to_obs: list[list[tuple[int, tuple[float, float], int, float]]] = []
    obs_to_canonical: dict[int, int] = {}

    for track in tracks:
        obs_ids = [obs_id for obs_id in track.obs_ids if obs_id in lookup]
        if len(obs_ids) < 2:
            continue
        xyz = torch.stack([lookup[obs_id]["xyz"] for obs_id in obs_ids])
        rgb = torch.stack([lookup[obs_id]["rgb"] for obs_id in obs_ids])
        weights = torch.tensor(
            [
                max(_obs_weight(track, obs_id), float(lookup[obs_id]["confidence"]) * 1e-3)
                for obs_id in obs_ids
            ],
            device=xyz.device,
            dtype=xyz.dtype,
        )
        center = _weighted_mean(xyz, weights)
        residual = torch.linalg.norm(xyz - center, dim=-1)
        if len(obs_ids) > 2 and cfg.trim_quantile < 1.0:
            cutoff = torch.quantile(residual, cfg.trim_quantile)
            keep = residual <= cutoff
            xyz = xyz[keep]
            rgb = rgb[keep]
            weights = weights[keep]
            residual = residual[keep]
            obs_ids = [obs_id for obs_id, keep_i in zip(obs_ids, keep.tolist()) if keep_i]
            center = _weighted_mean(xyz, weights)
            residual = torch.linalg.norm(xyz - center, dim=-1)

        canonical_id = len(xyz_items)
        xyz_items.append(center)
        rgb_items.append(_weighted_mean(rgb, weights).clamp(0.0, 1.0))
        mean_residual = float(residual.mean().item()) if residual.numel() else 0.0
        residual_items.append(mean_residual)
        support_items.append(len(obs_ids))
        conf_items.append(float(weights.mean().item()) / (1.0 + mean_residual))
        provenance: list[tuple[int, tuple[float, float], int, float]] = []
        for obs_id, weight in zip(obs_ids, weights.tolist()):
            record = lookup[obs_id]
            pixel = record["pixel_xy"]
            provenance.append(
                (
                    int(record["view_id"]),
                    (float(pixel[0].item()), float(pixel[1].item())),
                    int(obs_id),
                    float(weight),
                )
            )
            obs_to_canonical[int(obs_id)] = canonical_id
            used_obs.add(int(obs_id))
        canonical_to_obs.append(provenance)

    if cfg.include_singletons:
        for obs_id, record in lookup.items():
            if obs_id in used_obs or float(record["confidence"]) < cfg.singleton_conf_min:
                continue
            canonical_id = len(xyz_items)
            xyz_items.append(record["xyz"])
            rgb_items.append(record["rgb"])
            conf_items.append(float(record["confidence"]))
            support_items.append(1)
            residual_items.append(0.0)
            pixel = record["pixel_xy"]
            canonical_to_obs.append(
                [
                    (
                        int(record["view_id"]),
                        (float(pixel[0].item()), float(pixel[1].item())),
                        int(obs_id),
                        float(record["confidence"]),
                    )
                ]
            )
            obs_to_canonical[int(obs_id)] = canonical_id

    if xyz_items:
        xyz_out = torch.stack(xyz_items)
        rgb_out = torch.stack(rgb_items)
        device = xyz_out.device
    else:
        device = pointmaps[0].xyz.device
        xyz_out = torch.empty((0, 3), device=device)
        rgb_out = torch.empty((0, 3), device=device)
    return CanonicalCloud(
        xyz=xyz_out,
        rgb=rgb_out,
        confidence=torch.tensor(conf_items, device=device),
        support_count=torch.tensor(support_items, device=device, dtype=torch.long),
        residual=torch.tensor(residual_items, device=device),
        obs_to_canonical=obs_to_canonical,
        canonical_to_obs=canonical_to_obs,
    )
