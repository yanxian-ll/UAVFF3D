"""Typed cache records for frozen VGGT-Omega outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class VGGTCache:
    """A five-view VGGT cache using camera-to-world poses.

    Shapes follow the technical route:
      depth/depth_conf: [V, H, W]
      K: [V, 3, 3]
      T_wc: [V, 4, 4], camera -> world/canonical
      rgb: [V, H, W, 3], uint8 or float in [0, 1]
    """

    depth: torch.Tensor
    depth_conf: torch.Tensor
    K: torch.Tensor
    T_wc: torch.Tensor
    rgb: torch.Tensor
    dense_feat: torch.Tensor | None = None
    patch_feat: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.depth = self.depth.float()
        self.depth_conf = self.depth_conf.float()
        self.K = self.K.float()
        self.T_wc = self.T_wc.float()
        if self.rgb.dtype != torch.uint8:
            self.rgb = self.rgb.float()
        self.validate()

    @property
    def num_views(self) -> int:
        return int(self.depth.shape[0])

    @property
    def image_size(self) -> tuple[int, int]:
        return int(self.depth.shape[-2]), int(self.depth.shape[-1])

    @property
    def T_cw(self) -> torch.Tensor:
        return torch.linalg.inv(self.T_wc)

    def validate(self) -> None:
        if self.depth.ndim != 3:
            raise ValueError(f"depth must be [V,H,W], got {tuple(self.depth.shape)}")
        if self.depth_conf.shape != self.depth.shape:
            raise ValueError("depth_conf must match depth shape")
        v, h, w = self.depth.shape
        if self.K.shape != (v, 3, 3):
            raise ValueError(f"K must be [V,3,3], got {tuple(self.K.shape)}")
        if self.T_wc.shape != (v, 4, 4):
            raise ValueError(f"T_wc must be [V,4,4], got {tuple(self.T_wc.shape)}")
        if self.rgb.shape[:3] != (v, h, w) or self.rgb.shape[-1] != 3:
            raise ValueError(f"rgb must be [V,H,W,3], got {tuple(self.rgb.shape)}")
        for name, tensor in {"dense_feat": self.dense_feat, "patch_feat": self.patch_feat}.items():
            if tensor is None:
                continue
            if tensor.ndim != 4 or tensor.shape[0] != v:
                raise ValueError(f"{name} must be [V,Hf,Wf,C], got {tuple(tensor.shape)}")
            if tensor.shape[1] <= 0 or tensor.shape[2] <= 0 or tensor.shape[3] <= 0:
                raise ValueError(f"{name} spatial and channel dimensions must be positive")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name} contains NaN or Inf")
        for name, tensor in {
            "depth": self.depth,
            "depth_conf": self.depth_conf,
            "K": self.K,
            "T_wc": self.T_wc,
        }.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name} contains NaN or Inf")

    def to(self, device: torch.device | str) -> "VGGTCache":
        return VGGTCache(
            depth=self.depth.to(device),
            depth_conf=self.depth_conf.to(device),
            K=self.K.to(device),
            T_wc=self.T_wc.to(device),
            rgb=self.rgb.to(device),
            dense_feat=None if self.dense_feat is None else self.dense_feat.to(device),
            patch_feat=None if self.patch_feat is None else self.patch_feat.to(device),
            metadata=dict(self.metadata),
        )

    def save(self, path: str | Path) -> None:
        payload = {
            "depth": self.depth.cpu(),
            "depth_conf": self.depth_conf.cpu(),
            "K": self.K.cpu(),
            "T_wc": self.T_wc.cpu(),
            "rgb": self.rgb.cpu(),
            "dense_feat": None if self.dense_feat is None else self.dense_feat.cpu(),
            "patch_feat": None if self.patch_feat is None else self.patch_feat.cpu(),
            "metadata": self.metadata,
        }
        torch.save(payload, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> "VGGTCache":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls(**payload)
