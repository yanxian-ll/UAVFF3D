"""Forward hooks for exporting VGGT dense and patch teacher features."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass
class CapturedFeature:
    name: str
    tensor: torch.Tensor


@dataclass
class FeatureHookStore:
    """Context-managed feature capture for named modules."""

    model: nn.Module
    module_names: Iterable[str]
    detach: bool = True
    cpu: bool = True
    features: dict[str, torch.Tensor] = field(default_factory=dict, init=False)
    _handles: list[Any] = field(default_factory=list, init=False)

    def __enter__(self) -> "FeatureHookStore":
        modules = dict(self.model.named_modules())
        missing = [name for name in self.module_names if name not in modules]
        if missing:
            raise KeyError(f"modules not found for feature hooks: {missing}")
        for name in self.module_names:
            self._handles.append(modules[name].register_forward_hook(self._make_hook(name)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            tensor = first_tensor(output)
            if self.detach:
                tensor = tensor.detach()
            if self.cpu:
                tensor = tensor.cpu()
            self.features[name] = tensor

        return hook

    def require(self, name: str) -> torch.Tensor:
        if name not in self.features:
            raise KeyError(f"feature '{name}' was not captured")
        return self.features[name]

    def as_list(self) -> list[CapturedFeature]:
        return [CapturedFeature(name=name, tensor=tensor) for name, tensor in self.features.items()]


def first_tensor(value: Any) -> torch.Tensor:
    """Return the first tensor from common module-output containers."""
    if torch.is_tensor(value):
        return value
    if isinstance(value, dict):
        for item in value.values():
            try:
                return first_tensor(item)
            except TypeError:
                continue
    if isinstance(value, (list, tuple)):
        for item in value:
            try:
                return first_tensor(item)
            except TypeError:
                continue
    raise TypeError("hook output does not contain a tensor")


def normalize_feature_map(feature: torch.Tensor, channel_first: bool | None = None) -> torch.Tensor:
    """Normalize feature tensors to ``[B,H,W,C]`` when possible."""
    feature = feature.float()
    if feature.ndim == 4:
        if channel_first is True:
            return feature.permute(0, 2, 3, 1).contiguous()
        if channel_first is False:
            return feature
        if feature.shape[1] <= feature.shape[-1] and feature.shape[1] <= feature.shape[-2]:
            return feature.permute(0, 2, 3, 1).contiguous()
        return feature
    if feature.ndim == 3:
        return feature
    raise ValueError(f"feature must be [B,C,H,W], [B,H,W,C], or [B,N,C], got {tuple(feature.shape)}")


def project_feature_dim(feature: torch.Tensor, projection: nn.Module | torch.Tensor | None = None) -> torch.Tensor:
    """Optionally project cached teacher features to a compact channel count."""
    if projection is None:
        return feature.float()
    if isinstance(projection, nn.Module):
        return projection(feature.float())
    if projection.ndim != 2:
        raise ValueError("projection tensor must be [Cin,Cout]")
    if feature.shape[-1] != projection.shape[0]:
        raise ValueError(f"feature channels {feature.shape[-1]} do not match projection {projection.shape[0]}")
    return feature.float() @ projection.to(device=feature.device, dtype=feature.dtype)
