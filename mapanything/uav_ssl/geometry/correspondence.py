"""Pair correspondence graph with explicit uncertainty signals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

from mapanything.uav_ssl.datasets.point_record import Pointmap
from mapanything.uav_ssl.datasets.vggt_cache import VGGTCache
from mapanything.uav_ssl.geometry.projection import (
    bilinear_sample_map,
    cycle_reprojection_error,
    pixels_inside,
    project_world_to_view,
)

EdgeStatus = Literal["reliable", "uncertain", "conflict"]


@dataclass(frozen=True)
class PairEdge:
    obs_i: int
    obs_j: int
    view_i: int
    view_j: int
    repr_error: float
    depth_error: float
    cycle_error: float
    xyz_dist: float
    conf_i: float
    conf_j: float
    view_angle: float
    boundary_score: float
    weight: float
    status: EdgeStatus


@dataclass
class CorrespondenceConfig:
    repr_thresh: float = 1.5
    cycle_thresh: float = 2.0
    depth_abs_thresh: float = 0.05
    depth_rel_thresh: float = 0.02
    lookup_radius: int = 1
    sigma_repr: float = 1.5
    sigma_depth: float = 0.08
    sigma_cycle: float = 2.0
    reliable_weight_min: float = 0.05
    min_confidence: float = 0.0
    border: int = 1


def _build_pixel_lookup(pointmap: Pointmap) -> dict[tuple[int, int], list[int]]:
    lookup: dict[tuple[int, int], list[int]] = {}
    pixels = torch.round(pointmap.pixel_xy).long().cpu().tolist()
    for idx, (x, y) in enumerate(pixels):
        lookup.setdefault((int(x), int(y)), []).append(idx)
    return lookup


def _candidate_indices(
    lookup: dict[tuple[int, int], list[int]],
    pixel_xy: torch.Tensor,
    radius: int,
) -> list[int]:
    x0 = int(round(float(pixel_xy[0].item())))
    y0 = int(round(float(pixel_xy[1].item())))
    candidates: list[int] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            candidates.extend(lookup.get((x0 + dx, y0 + dy), []))
    return candidates


def _view_angle_degrees(view_dir_i: torch.Tensor, view_dir_j: torch.Tensor) -> float:
    cos = torch.sum(view_dir_i * view_dir_j).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cos)).item())


def _view_angle_gate(angle_deg: float) -> float:
    if angle_deg < 1.0:
        return 0.5
    if angle_deg <= 35.0:
        return 1.0
    if angle_deg <= 70.0:
        return max(0.2, 1.0 - (angle_deg - 35.0) / 50.0)
    return 0.2


def _edge_weight(
    repr_error: float,
    depth_error: float,
    cycle_error: float,
    conf_i: float,
    conf_j: float,
    view_angle: float,
    boundary_score: float,
    cfg: CorrespondenceConfig,
) -> float:
    conf_i = max(float(conf_i), 1e-4)
    conf_j = max(float(conf_j), 1e-4)
    log_w = (
        math.log(conf_i)
        + math.log(conf_j)
        - (repr_error**2) / max(cfg.sigma_repr**2, 1e-8)
        - (depth_error**2) / max(cfg.sigma_depth**2, 1e-8)
        - (cycle_error**2) / max(cfg.sigma_cycle**2, 1e-8)
        + math.log(max(_view_angle_gate(view_angle), 1e-4))
        + math.log(max(boundary_score, 1e-4))
    )
    return float(math.exp(max(min(log_w, 20.0), -50.0)))


def build_pair_edges(
    source: Pointmap,
    target: Pointmap,
    cache: VGGTCache,
    cfg: CorrespondenceConfig | None = None,
) -> list[PairEdge]:
    cfg = cfg or CorrespondenceConfig()
    if len(source) == 0 or len(target) == 0:
        return []
    view_i = int(source.view_id[0].item())
    view_j = int(target.view_id[0].item())
    h, w = cache.image_size
    target_lookup = _build_pixel_lookup(target)
    proj_xy, proj_z = project_world_to_view(source.xyz, cache.K[view_j], cache.T_wc[view_j])
    inside = pixels_inside(proj_xy, h, w, border=cfg.border) & (proj_z > 0)
    target_dense_depth = bilinear_sample_map(cache.depth[view_j], proj_xy.clamp_min(0))

    edges: list[PairEdge] = []
    source_indices = torch.nonzero(inside, as_tuple=False).flatten().cpu().tolist()
    for src_idx in source_indices:
        if float(source.confidence[src_idx].item()) < cfg.min_confidence:
            continue
        candidates = _candidate_indices(target_lookup, proj_xy[src_idx], cfg.lookup_radius)
        if not candidates:
            continue
        cand_tensor = torch.tensor(candidates, device=target.xyz.device, dtype=torch.long)
        repr_errors = torch.linalg.norm(target.pixel_xy[cand_tensor] - proj_xy[src_idx], dim=-1)
        depth_errors = torch.abs(target.depth[cand_tensor] - proj_z[src_idx])
        depth_limit = cfg.depth_abs_thresh + cfg.depth_rel_thresh * abs(float(proj_z[src_idx].item()))
        score = repr_errors + depth_errors / max(depth_limit, 1e-6)
        best_local = int(torch.argmin(score).item())
        tgt_idx = int(cand_tensor[best_local].item())

        repr_error = float(repr_errors[best_local].item())
        depth_error = float(depth_errors[best_local].item())
        cycle_error = float(
            cycle_reprojection_error(
                target.xyz[tgt_idx : tgt_idx + 1],
                source.pixel_xy[src_idx : src_idx + 1],
                cache.K[view_i],
                cache.T_wc[view_i],
            )[0].item()
        )
        xyz_dist = float(torch.linalg.norm(source.xyz[src_idx] - target.xyz[tgt_idx]).item())
        conf_i = float(source.confidence[src_idx].item())
        conf_j = float(target.confidence[tgt_idx].item())
        view_angle = _view_angle_degrees(source.view_dir[src_idx], target.view_dir[tgt_idx])
        boundary_score = float(
            torch.minimum(source.boundary_score[src_idx], target.boundary_score[tgt_idx]).item()
        )
        weight = _edge_weight(
            repr_error,
            depth_error,
            cycle_error,
            conf_i,
            conf_j,
            view_angle,
            boundary_score,
            cfg,
        )
        dense_depth_error = abs(float(target_dense_depth[src_idx].item()) - float(proj_z[src_idx].item()))
        if dense_depth_error > depth_limit * 3.0:
            status: EdgeStatus = "conflict"
        elif (
            repr_error <= cfg.repr_thresh
            and depth_error <= depth_limit
            and cycle_error <= cfg.cycle_thresh
            and conf_i >= cfg.min_confidence
            and conf_j >= cfg.min_confidence
            and weight >= cfg.reliable_weight_min
        ):
            status = "reliable"
        else:
            status = "uncertain"
        edges.append(
            PairEdge(
                obs_i=int(source.obs_id[src_idx].item()),
                obs_j=int(target.obs_id[tgt_idx].item()),
                view_i=view_i,
                view_j=view_j,
                repr_error=repr_error,
                depth_error=depth_error,
                cycle_error=cycle_error,
                xyz_dist=xyz_dist,
                conf_i=conf_i,
                conf_j=conf_j,
                view_angle=view_angle,
                boundary_score=boundary_score,
                weight=weight,
                status=status,
            )
        )
    return edges


def build_all_pair_edges(
    pointmaps: list[Pointmap],
    cache: VGGTCache,
    cfg: CorrespondenceConfig | None = None,
) -> list[PairEdge]:
    edges: list[PairEdge] = []
    for i, source in enumerate(pointmaps):
        for j, target in enumerate(pointmaps):
            if i == j:
                continue
            edges.extend(build_pair_edges(source, target, cache, cfg=cfg))
    return edges
