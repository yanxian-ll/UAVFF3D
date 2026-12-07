"""Point records used by UAV SSL geometry and pretraining stages."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Pointmap:
    obs_id: torch.Tensor
    view_id: torch.Tensor
    pixel_xy: torch.Tensor
    xyz: torch.Tensor
    rgb: torch.Tensor
    depth: torch.Tensor
    confidence: torch.Tensor
    view_dir: torch.Tensor
    camera_center: torch.Tensor
    depth_grad: torch.Tensor
    boundary_score: torch.Tensor
    dense_feat: torch.Tensor | None = None
    patch_feat: torch.Tensor | None = None

    def __post_init__(self) -> None:
        self.obs_id = self.obs_id.long()
        self.view_id = self.view_id.long()
        float_fields = [
            "pixel_xy",
            "xyz",
            "rgb",
            "depth",
            "confidence",
            "view_dir",
            "camera_center",
            "depth_grad",
            "boundary_score",
        ]
        for name in float_fields:
            setattr(self, name, getattr(self, name).float())
        self.validate()

    def __len__(self) -> int:
        return int(self.obs_id.numel())

    def validate(self) -> None:
        n = int(self.obs_id.numel())
        expected = {
            "view_id": (n,),
            "pixel_xy": (n, 2),
            "xyz": (n, 3),
            "rgb": (n, 3),
            "depth": (n,),
            "confidence": (n,),
            "view_dir": (n, 3),
            "camera_center": (n, 3),
            "depth_grad": (n,),
            "boundary_score": (n,),
        }
        for name, shape in expected.items():
            if tuple(getattr(self, name).shape) != shape:
                raise ValueError(f"{name} must be {shape}, got {tuple(getattr(self, name).shape)}")
        for name in ["pixel_xy", "xyz", "rgb", "depth", "confidence", "view_dir"]:
            if not torch.isfinite(getattr(self, name)).all():
                raise ValueError(f"{name} contains NaN or Inf")
        for name in ["dense_feat", "patch_feat"]:
            value = getattr(self, name)
            if value is None:
                continue
            if value.ndim != 2 or value.shape[0] != n:
                raise ValueError(f"{name} must be [N,C], got {tuple(value.shape)}")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} contains NaN or Inf")

    def select(self, mask: torch.Tensor) -> "Pointmap":
        kwargs = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            kwargs[name] = None if value is None else value[mask]
        return Pointmap(**kwargs)

    @staticmethod
    def concat(pointmaps: list["Pointmap"]) -> "Pointmap":
        if not pointmaps:
            raise ValueError("pointmaps cannot be empty")
        kwargs = {}
        for name in pointmaps[0].__dataclass_fields__:
            values = [getattr(p, name) for p in pointmaps]
            if values[0] is None:
                kwargs[name] = None
            else:
                kwargs[name] = torch.cat(values, dim=0)
        return Pointmap(**kwargs)


@dataclass
class CanonicalCloud:
    xyz: torch.Tensor
    rgb: torch.Tensor
    confidence: torch.Tensor
    support_count: torch.Tensor
    residual: torch.Tensor
    obs_to_canonical: dict[int, int]
    canonical_to_obs: list[list[tuple[int, tuple[float, float], int, float]]]
    normal: torch.Tensor | None = None

    def __post_init__(self) -> None:
        self.xyz = self.xyz.float()
        self.rgb = self.rgb.float()
        self.confidence = self.confidence.float()
        self.support_count = self.support_count.long()
        self.residual = self.residual.float()
        if self.normal is not None:
            self.normal = self.normal.float()
        self.validate()

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    def validate(self) -> None:
        n = int(self.xyz.shape[0])
        if self.xyz.shape != (n, 3) or self.rgb.shape != (n, 3):
            raise ValueError("xyz and rgb must be [N,3]")
        if self.confidence.shape != (n,):
            raise ValueError("confidence must be [N]")
        if self.support_count.shape != (n,):
            raise ValueError("support_count must be [N]")
        if self.residual.shape != (n,):
            raise ValueError("residual must be [N]")
        if len(self.canonical_to_obs) != n:
            raise ValueError("canonical_to_obs length must match N")
        if self.normal is not None and self.normal.shape != (n, 3):
            raise ValueError("normal must be [N,3]")
