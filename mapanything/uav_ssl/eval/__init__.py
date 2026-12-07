"""Diagnostics for UAV SSL preprocessing."""

from mapanything.uav_ssl.eval.correspondence_metrics import (
    observation_coverage,
    summarize_canonical_cloud,
    summarize_edges,
    summarize_edges_by_pair,
    summarize_pilot0_geometry,
    summarize_pointmap_coverage,
    summarize_tracks,
)
from mapanything.uav_ssl.eval.geometry_diagnostics import (
    evaluate_pilot0_go_gates,
    GeometryGateCheck,
    GeometryGateConfig,
    GeometryGateResult,
)

__all__ = [
    "GeometryGateCheck",
    "GeometryGateConfig",
    "GeometryGateResult",
    "evaluate_pilot0_go_gates",
    "observation_coverage",
    "summarize_canonical_cloud",
    "summarize_edges",
    "summarize_edges_by_pair",
    "summarize_pilot0_geometry",
    "summarize_pointmap_coverage",
    "summarize_tracks",
]
