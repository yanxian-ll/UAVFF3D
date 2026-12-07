"""Scene-level image grouping for five-frame UAV SSL samples."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SceneSample:
    scene_id: str
    image_paths: list[str]
    frame_ids: list[int]
    raw_intrinsics: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, expected_views: int = 5) -> None:
        if len(self.image_paths) != expected_views:
            raise ValueError(f"expected {expected_views} image paths, got {len(self.image_paths)}")
        if len(self.frame_ids) != expected_views:
            raise ValueError(f"expected {expected_views} frame ids, got {len(self.frame_ids)}")


def make_local_window_samples(
    scene_id: str,
    image_paths: list[str | Path],
    num_views: int = 5,
    stride: int = 1,
) -> list[SceneSample]:
    """Build deterministic local-window frame groups."""
    if num_views <= 0:
        raise ValueError("num_views must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    paths = [str(path) for path in image_paths]
    samples: list[SceneSample] = []
    for start in range(0, max(0, len(paths) - num_views + 1), stride):
        frame_ids = list(range(start, start + num_views))
        samples.append(
            SceneSample(
                scene_id=scene_id,
                image_paths=paths[start : start + num_views],
                frame_ids=frame_ids,
            )
        )
    return samples
