"""Build bounded multi-view tracks from reliable pair edges."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from mapanything.uav_ssl.datasets.point_record import Pointmap
from mapanything.uav_ssl.geometry.correspondence import PairEdge


@dataclass
class Track:
    track_id: int
    obs_ids: list[int]
    view_ids: list[int]
    edge_weights: dict[tuple[int, int], float] = field(default_factory=dict)
    center_xyz: torch.Tensor | None = None
    diameter: float = 0.0
    mean_weight: float = 0.0
    support_count: int = 0
    residual_stats: dict[str, float] = field(default_factory=dict)


@dataclass
class TrackBuilderConfig:
    min_edge_weight: float = 0.05
    max_diameter: float = 0.15
    max_center_dist: float = 0.12
    min_support_count: int = 2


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


def _finalize(track: Track, lookup: dict[int, dict[str, object]]) -> None:
    xyz = torch.stack([lookup[obs_id]["xyz"] for obs_id in track.obs_ids])
    center = xyz.mean(dim=0)
    residual = torch.linalg.norm(xyz - center, dim=-1)
    if len(track.obs_ids) > 1:
        diameter = float(torch.pdist(xyz).max().item())
    else:
        diameter = 0.0
    weights = list(track.edge_weights.values())
    track.center_xyz = center
    track.diameter = diameter
    track.mean_weight = float(sum(weights) / max(len(weights), 1))
    track.support_count = len(track.obs_ids)
    track.residual_stats = {
        "mean": float(residual.mean().item()) if residual.numel() else 0.0,
        "max": float(residual.max().item()) if residual.numel() else 0.0,
    }


def _can_add(
    track: Track,
    obs_id: int,
    edge: PairEdge,
    lookup: dict[int, dict[str, object]],
    cfg: TrackBuilderConfig,
) -> bool:
    view_id = int(lookup[obs_id]["view_id"])
    if view_id in track.view_ids:
        return False
    candidate_obs = track.obs_ids + [obs_id]
    xyz = torch.stack([lookup[item]["xyz"] for item in candidate_obs])
    center = xyz.mean(dim=0)
    residual = torch.linalg.norm(xyz - center, dim=-1)
    diameter = float(torch.pdist(xyz).max().item()) if len(candidate_obs) > 1 else 0.0
    has_pair_support = edge.obs_i in track.obs_ids or edge.obs_j in track.obs_ids
    return bool(
        has_pair_support
        and float(residual[-1].item()) <= cfg.max_center_dist
        and diameter <= cfg.max_diameter
    )


def build_tracks(
    edges: list[PairEdge],
    pointmaps: list[Pointmap],
    cfg: TrackBuilderConfig | None = None,
) -> list[Track]:
    cfg = cfg or TrackBuilderConfig()
    lookup = _obs_lookup(pointmaps)
    reliable = [
        edge
        for edge in edges
        if edge.status == "reliable" and edge.weight >= cfg.min_edge_weight
    ]
    reliable.sort(key=lambda edge: edge.weight, reverse=True)

    tracks: list[Track] = []
    obs_to_track: dict[int, int] = {}

    def add_edge_weight(track: Track, edge: PairEdge) -> None:
        key = tuple(sorted((edge.obs_i, edge.obs_j)))
        track.edge_weights[key] = max(track.edge_weights.get(key, 0.0), edge.weight)

    for edge in reliable:
        if edge.obs_i not in lookup or edge.obs_j not in lookup:
            continue
        ti = obs_to_track.get(edge.obs_i)
        tj = obs_to_track.get(edge.obs_j)
        if ti is None and tj is None:
            if lookup[edge.obs_i]["view_id"] == lookup[edge.obs_j]["view_id"]:
                continue
            track = Track(
                track_id=len(tracks),
                obs_ids=[edge.obs_i, edge.obs_j],
                view_ids=[
                    int(lookup[edge.obs_i]["view_id"]),
                    int(lookup[edge.obs_j]["view_id"]),
                ],
            )
            add_edge_weight(track, edge)
            _finalize(track, lookup)
            if track.diameter <= cfg.max_diameter:
                obs_to_track[edge.obs_i] = track.track_id
                obs_to_track[edge.obs_j] = track.track_id
                tracks.append(track)
            continue
        if ti is not None and tj is None:
            track = tracks[ti]
            if _can_add(track, edge.obs_j, edge, lookup, cfg):
                track.obs_ids.append(edge.obs_j)
                track.view_ids.append(int(lookup[edge.obs_j]["view_id"]))
                add_edge_weight(track, edge)
                _finalize(track, lookup)
                obs_to_track[edge.obs_j] = track.track_id
            continue
        if tj is not None and ti is None:
            track = tracks[tj]
            if _can_add(track, edge.obs_i, edge, lookup, cfg):
                track.obs_ids.append(edge.obs_i)
                track.view_ids.append(int(lookup[edge.obs_i]["view_id"]))
                add_edge_weight(track, edge)
                _finalize(track, lookup)
                obs_to_track[edge.obs_i] = track.track_id
            continue
        if ti == tj and ti is not None:
            add_edge_weight(tracks[ti], edge)
            _finalize(tracks[ti], lookup)

    kept: list[Track] = []
    for track in tracks:
        if track.support_count >= cfg.min_support_count:
            track.track_id = len(kept)
            kept.append(track)
    return kept
