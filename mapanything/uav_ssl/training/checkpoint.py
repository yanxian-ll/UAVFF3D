"""Checkpoint helpers for UAV SSL offline pretraining."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class UAVSSLCheckpointLoadResult:
    version: int
    optimizer_loaded: bool
    metadata: dict[str, object] = field(default_factory=dict)
    epoch_reports: list[dict[str, object]] = field(default_factory=list)


def save_uav_ssl_checkpoint(
    path: str | Path,
    student,
    teacher=None,
    optimizer: torch.optim.Optimizer | None = None,
    metadata: dict[str, object] | None = None,
    epoch_reports: list[dict[str, object]] | None = None,
) -> None:
    payload = {
        "version": 1,
        "student": student.state_dict(),
        "teacher": None if teacher is None else teacher.teacher.state_dict(),
        "optimizer": None if optimizer is None else optimizer.state_dict(),
        "metadata": dict(metadata or {}),
        "epoch_reports": list(epoch_reports or []),
    }
    torch.save(payload, Path(path))


def load_uav_ssl_checkpoint(
    path: str | Path,
    student,
    teacher=None,
    optimizer: torch.optim.Optimizer | None = None,
) -> UAVSSLCheckpointLoadResult:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    student.load_state_dict(payload["student"])
    if teacher is not None and payload.get("teacher") is not None:
        teacher.teacher.load_state_dict(payload["teacher"])
    optimizer_loaded = False
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
        optimizer_loaded = True
    return UAVSSLCheckpointLoadResult(
        version=int(payload.get("version", 1)),
        optimizer_loaded=optimizer_loaded,
        metadata=dict(payload.get("metadata", {})),
        epoch_reports=list(payload.get("epoch_reports", [])),
    )
