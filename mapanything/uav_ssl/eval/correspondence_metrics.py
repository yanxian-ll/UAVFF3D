"""Diagnostics for UAV SSL geometry quality.

These helpers are intentionally lightweight: they turn the Pilot-0 geometry
pipeline into scalar metrics that can be logged before any representation
learning is involved.
"""

from __future__ import annotations

from collections import Counter

import torch

from mapanything.uav_ssl.datasets.point_record import CanonicalCloud, Pointmap
from mapanything.uav_ssl.geometry.correspondence import PairEdge
from mapanything.uav_ssl.geometry.track_builder import Track

ScalarSummary = dict[str, float | int]


def _safe_tensor(values: list[float | int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32) if values else torch.empty(0)


def _add_distribution_stats(summary: ScalarSummary, prefix: str, values: torch.Tensor) -> None:
    if values.numel() == 0:
        return
    summary[f"{prefix}_mean"] = float(values.mean().item())
    summary[f"{prefix}_median"] = float(values.median().item())
    summary[f"{prefix}_p90"] = float(torch.quantile(values, 0.90).item())
    summary[f"{prefix}_max"] = float(values.max().item())


def summarize_edges(edges: list[PairEdge]) -> ScalarSummary:
    counts = Counter(edge.status for edge in edges)
    summary: ScalarSummary = {
        "num_edges": len(edges),
        "num_reliable": counts.get("reliable", 0),
        "num_uncertain": counts.get("uncertain", 0),
        "num_conflict": counts.get("conflict", 0),
    }
    total = max(len(edges), 1)
    summary["reliable_ratio"] = float(summary["num_reliable"]) / total
    summary["uncertain_ratio"] = float(summary["num_uncertain"]) / total
    summary["conflict_ratio"] = float(summary["num_conflict"]) / total

    _add_distribution_stats(summary, "weight", _safe_tensor([edge.weight for edge in edges]))
    _add_distribution_stats(summary, "repr_error", _safe_tensor([edge.repr_error for edge in edges]))
    _add_distribution_stats(summary, "depth_error", _safe_tensor([edge.depth_error for edge in edges]))
    _add_distribution_stats(summary, "cycle_error", _safe_tensor([edge.cycle_error for edge in edges]))
    _add_distribution_stats(summary, "xyz_dist", _safe_tensor([edge.xyz_dist for edge in edges]))

    reliable = [edge for edge in edges if edge.status == "reliable"]
    _add_distribution_stats(summary, "reliable_weight", _safe_tensor([edge.weight for edge in reliable]))
    _add_distribution_stats(summary, "reliable_repr_error", _safe_tensor([edge.repr_error for edge in reliable]))
    _add_distribution_stats(summary, "reliable_depth_error", _safe_tensor([edge.depth_error for edge in reliable]))
    return summary


def observation_coverage(edges: list[PairEdge], obs_ids: torch.Tensor) -> float:
    if obs_ids.numel() == 0:
        return 0.0
    reliable_obs = {
        edge.obs_i
        for edge in edges
        if edge.status == "reliable"
    } | {
        edge.obs_j
        for edge in edges
        if edge.status == "reliable"
    }
    total = {int(obs_id) for obs_id in obs_ids.cpu().tolist()}
    return len(reliable_obs & total) / max(len(total), 1)


def summarize_edges_by_pair(edges: list[PairEdge]) -> dict[str, ScalarSummary]:
    grouped: dict[tuple[int, int], list[PairEdge]] = {}
    for edge in edges:
        grouped.setdefault((edge.view_i, edge.view_j), []).append(edge)
    return {
        f"{pair[0]}->{pair[1]}": summarize_edges(pair_edges)
        for pair, pair_edges in sorted(grouped.items())
    }


def summarize_pointmap_coverage(edges: list[PairEdge], pointmaps: list[Pointmap]) -> ScalarSummary:
    summary: ScalarSummary = {}
    all_obs_ids = []
    for pointmap in pointmaps:
        if len(pointmap) == 0:
            continue
        view_id = int(pointmap.view_id[0].item())
        coverage = observation_coverage(edges, pointmap.obs_id)
        summary[f"view_{view_id}_coverage"] = coverage
        summary[f"view_{view_id}_num_observations"] = len(pointmap)
        all_obs_ids.append(pointmap.obs_id)
    if all_obs_ids:
        summary["overall_coverage"] = observation_coverage(edges, torch.cat(all_obs_ids))
        summary["num_observations"] = int(sum(len(pointmap) for pointmap in pointmaps))
    else:
        summary["overall_coverage"] = 0.0
        summary["num_observations"] = 0
    return summary


def summarize_tracks(tracks: list[Track]) -> ScalarSummary:
    summary: ScalarSummary = {"num_tracks": len(tracks)}
    if not tracks:
        return summary

    supports = _safe_tensor([track.support_count for track in tracks])
    diameters = _safe_tensor([track.diameter for track in tracks])
    mean_weights = _safe_tensor([track.mean_weight for track in tracks])
    residual_means = _safe_tensor([track.residual_stats.get("mean", 0.0) for track in tracks])
    residual_maxes = _safe_tensor([track.residual_stats.get("max", 0.0) for track in tracks])

    _add_distribution_stats(summary, "track_support", supports)
    _add_distribution_stats(summary, "track_diameter", diameters)
    _add_distribution_stats(summary, "track_mean_weight", mean_weights)
    _add_distribution_stats(summary, "track_residual_mean", residual_means)
    _add_distribution_stats(summary, "track_residual_max", residual_maxes)
    for support_count, count in sorted(Counter(int(track.support_count) for track in tracks).items()):
        summary[f"num_tracks_support_{support_count}"] = count
    return summary


def summarize_canonical_cloud(cloud: CanonicalCloud) -> ScalarSummary:
    n = len(cloud)
    summary: ScalarSummary = {
        "num_canonical_points": n,
        "num_tracked_points": int((cloud.support_count >= 2).sum().item()) if n else 0,
        "num_singleton_points": int((cloud.support_count == 1).sum().item()) if n else 0,
    }
    summary["tracked_ratio"] = float(summary["num_tracked_points"]) / max(n, 1)
    summary["singleton_ratio"] = float(summary["num_singleton_points"]) / max(n, 1)
    if n == 0:
        return summary

    _add_distribution_stats(summary, "canonical_confidence", cloud.confidence.detach().cpu())
    _add_distribution_stats(summary, "canonical_residual", cloud.residual.detach().cpu())
    _add_distribution_stats(summary, "canonical_support", cloud.support_count.detach().cpu().float())
    return summary


def summarize_pilot0_geometry(
    edges: list[PairEdge],
    pointmaps: list[Pointmap],
    tracks: list[Track],
    cloud: CanonicalCloud,
) -> dict[str, object]:
    """Return a nested Pilot-0 report for logging or JSON serialization."""
    return {
        "edges": summarize_edges(edges),
        "edges_by_pair": summarize_edges_by_pair(edges),
        "coverage": summarize_pointmap_coverage(edges, pointmaps),
        "tracks": summarize_tracks(tracks),
        "canonical_cloud": summarize_canonical_cloud(cloud),
    }
