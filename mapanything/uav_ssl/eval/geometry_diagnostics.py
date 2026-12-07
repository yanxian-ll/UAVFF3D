"""Pilot-0 geometry go-gate diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GeometryGateConfig:
    min_overall_coverage: float = 0.05
    min_reliable_ratio: float = 0.2
    max_conflict_ratio: float = 0.3
    min_tracks: int = 2000
    min_tracked_ratio: float = 0.2
    max_track_residual_mean: float = 0.2
    max_canonical_residual_mean: float = 0.2


@dataclass
class GeometryGateCheck:
    name: str
    value: float
    threshold: float
    passed: bool
    direction: str

    def as_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


@dataclass
class GeometryGateResult:
    passed: bool
    checks: list[GeometryGateCheck] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "checks": [check.as_dict() for check in self.checks],
            "missing_fields": list(self.missing_fields),
        }


def _get(report: dict[str, object], dotted: str):
    cur = report
    for part in dotted.split('.'):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _check_min(name: str, value: float, threshold: float) -> GeometryGateCheck:
    return GeometryGateCheck(name=name, value=float(value), threshold=float(threshold), passed=float(value) >= threshold, direction=">=")


def _check_max(name: str, value: float, threshold: float) -> GeometryGateCheck:
    return GeometryGateCheck(name=name, value=float(value), threshold=float(threshold), passed=float(value) <= threshold, direction="<=")


def evaluate_pilot0_go_gates(report: dict[str, object], cfg: GeometryGateConfig | None = None) -> GeometryGateResult:
    cfg = cfg or GeometryGateConfig()
    specs = [
        ("coverage.overall_coverage", "overall_coverage", cfg.min_overall_coverage, "min"),
        ("edges.reliable_ratio", "reliable_ratio", cfg.min_reliable_ratio, "min"),
        ("edges.conflict_ratio", "conflict_ratio", cfg.max_conflict_ratio, "max"),
        ("tracks.num_tracks", "num_tracks", cfg.min_tracks, "min"),
        ("canonical_cloud.tracked_ratio", "tracked_ratio", cfg.min_tracked_ratio, "min"),
        ("tracks.track_residual_mean_mean", "track_residual_mean", cfg.max_track_residual_mean, "max"),
        ("canonical_cloud.canonical_residual_mean", "canonical_residual_mean", cfg.max_canonical_residual_mean, "max"),
    ]
    checks = []
    missing = []
    for dotted, name, threshold, mode in specs:
        value = _get(report, dotted)
        if value is None:
            missing.append(dotted)
            continue
        checks.append(_check_min(name, float(value), float(threshold)) if mode == "min" else _check_max(name, float(value), float(threshold)))
    return GeometryGateResult(passed=(not missing and all(check.passed for check in checks)), checks=checks, missing_fields=missing)
