"""Named pilot experiment presets from the UAV SSL technical route."""

from __future__ import annotations

from dataclasses import dataclass, replace

from mapanything.uav_ssl.ssl.feature_target import FeatureKind
from mapanything.uav_ssl.ssl.pretrain_objective import PretrainLossConfig


@dataclass(frozen=True)
class BatchTargetConfig:
    include_normal: bool = False
    feature_kind: FeatureKind | None = None
    feature_tracked_only: bool = True
    position_target: bool = False
    position_image_size: tuple[int, int] | None = None
    position_tracked_only: bool = True


@dataclass(frozen=True)
class ModelHeadConfig:
    prototype_dim: int | None = 128
    feature_dim: int | None = None
    position_dim: int | None = None


@dataclass(frozen=True)
class PretrainExperimentPreset:
    name: str
    description: str
    batch: BatchTargetConfig
    loss: PretrainLossConfig
    heads: ModelHeadConfig

    def with_overrides(
        self,
        *,
        batch: dict[str, object] | None = None,
        loss: dict[str, object] | None = None,
        heads: dict[str, object] | None = None,
    ) -> "PretrainExperimentPreset":
        return PretrainExperimentPreset(
            name=self.name,
            description=self.description,
            batch=replace(self.batch, **dict(batch or {})),
            loss=replace(self.loss, **dict(loss or {})),
            heads=replace(self.heads, **dict(heads or {})),
        )

    @property
    def enabled_terms(self) -> tuple[str, ...]:
        terms = []
        if self.loss.sonata_weight > 0:
            terms.append("sonata")
        if self.loss.f2c_weight > 0:
            terms.append("f2c")
        if self.loss.contrast_weight > 0:
            terms.append("contrast")
        if self.loss.position_weight > 0:
            terms.append("position")
        if self.loss.feature_weight > 0:
            terms.append("feature")
        if self.loss.lam3c_noise_weight > 0:
            terms.append("lam3c_noise")
        if self.loss.lam3c_laplacian_weight > 0:
            terms.append("lam3c_laplacian")
        return tuple(terms)


def available_pretrain_presets() -> tuple[str, ...]:
    return tuple(sorted(_PRESETS))


def get_pretrain_preset(name: str) -> PretrainExperimentPreset:
    key = name.lower()
    if key not in _PRESETS:
        known = ", ".join(available_pretrain_presets())
        raise KeyError(f"unknown UAV SSL preset '{name}'. Available presets: {known}")
    return _PRESETS[key]


def _preset(
    name: str,
    description: str,
    *,
    sonata: float = 0.0,
    f2c: float = 0.0,
    contrast: float = 0.0,
    position: float = 0.0,
    feature: float = 0.0,
    lam3c_noise: float = 0.0,
    lam3c_laplacian: float = 0.0,
    feature_kind: FeatureKind | None = None,
    feature_dim: int | None = None,
    position_target: bool = False,
) -> PretrainExperimentPreset:
    return PretrainExperimentPreset(
        name=name,
        description=description,
        batch=BatchTargetConfig(
            feature_kind=feature_kind,
            position_target=position_target,
        ),
        loss=PretrainLossConfig(
            f2c_weight=f2c,
            sonata_weight=sonata,
            contrast_weight=contrast,
            position_weight=position,
            feature_weight=feature,
            lam3c_noise_weight=lam3c_noise,
            lam3c_laplacian_weight=lam3c_laplacian,
        ),
        heads=ModelHeadConfig(
            prototype_dim=128 if sonata > 0 or f2c > 0 else None,
            feature_dim=feature_dim,
            position_dim=2 if position_target or position > 0 else None,
        ),
    )


_PRESETS: dict[str, PretrainExperimentPreset] = {
    "e1": _preset("E1", "Canonical fused cloud + Sonata baseline.", sonata=1.0),
    "e2": _preset("E2", "Sonata + hard frame-to-canonical distillation.", sonata=1.0, f2c=1.0),
    "e3": _preset("E3", "Sonata + uncertainty-weighted frame-to-canonical distillation.", sonata=1.0, f2c=1.0),
    "e4": _preset("E4", "Sonata + weighted f2c + direct track contrast baseline.", sonata=1.0, f2c=1.0, contrast=0.25),
    "e5": _preset("E5", "Sonata + weighted f2c + weighted multi-view contrast.", sonata=1.0, f2c=1.0, contrast=1.0),
    "e6": _preset("E6", "Sonata + weighted f2c + dense VGGT feature target.", sonata=1.0, f2c=1.0, feature=0.5, feature_kind="dense"),
    "l1": _preset("L1", "Sonata + weighted f2c + LAM3C noise and Laplacian regularizers.", sonata=1.0, f2c=1.0, lam3c_noise=0.1, lam3c_laplacian=0.05),
    "b0": _preset("B0", "SimC3D-style 2D position target baseline.", sonata=1.0, position=0.5, position_target=True),
    "b1": _preset("B1", "Dense VGGT feature teacher target.", sonata=1.0, feature=0.5, feature_kind="dense"),
    "b2": _preset("B2", "Patch VGGT feature teacher target.", sonata=1.0, feature=0.5, feature_kind="patch"),
}
