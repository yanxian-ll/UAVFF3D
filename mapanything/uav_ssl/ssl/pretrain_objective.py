"""Batch and loss composition helpers for UAV SSL pretraining.

This module deliberately avoids owning data sampling or model definitions.  It
only packages the geometry sample into PointTransformer-style inputs and wires
the existing self-supervised objectives through provenance-safe tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from mapanything.uav_ssl.datasets.pretrain_sample import PretrainSample
from mapanything.uav_ssl.models.ptv3_input import (
    canonical_cloud_to_pt_input,
    pretrain_sample_frames_to_pt_input,
    PTInput,
)
from mapanything.uav_ssl.ssl.feature_target import (
    build_canonical_feature_target,
    canonical_feature_cosine_loss,
    CanonicalFeatureTarget,
    FeatureKind,
)
from mapanything.uav_ssl.ssl.frame_to_canonical import weighted_frame_to_canonical_loss
from mapanything.uav_ssl.ssl.lam3c_regularizers import (
    boundary_aware_laplacian_loss,
    noise_consistency_loss,
)
from mapanything.uav_ssl.ssl.multiview_contrast import track_multiview_contrast_loss
from mapanything.uav_ssl.ssl.simc3d_targets import (
    build_canonical_position_target,
    canonical_position_smooth_l1_loss,
    CanonicalPositionTarget,
)
from mapanything.uav_ssl.ssl.sonata_loss import prototype_cross_entropy


@dataclass
class PretrainBatch:
    """Model-facing tensors for one fused UAV SSL sample."""

    canonical_input: PTInput
    frame_input: PTInput
    obs_to_canonical: torch.Tensor
    association_weight: torch.Tensor
    merged_obs_ids: torch.Tensor
    sample: PretrainSample
    canonical_feature_target: CanonicalFeatureTarget | None = None
    canonical_position_target: CanonicalPositionTarget | None = None
    diagnostics: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.obs_to_canonical = self.obs_to_canonical.long()
        self.association_weight = self.association_weight.float()
        self.merged_obs_ids = self.merged_obs_ids.long()
        self.validate()

    def validate(self) -> None:
        n_obs = int(self.merged_obs_ids.numel())
        n_canonical = int(self.canonical_input.coord.shape[0])
        if self.frame_input.coord.shape[0] != n_obs:
            raise ValueError("frame_input points must align with merged observations")
        if self.obs_to_canonical.shape != (n_obs,):
            raise ValueError("obs_to_canonical must be [N_obs]")
        if self.association_weight.shape != (n_obs,):
            raise ValueError("association_weight must be [N_obs]")
        valid = self.obs_to_canonical >= 0
        if torch.any(valid) and int(self.obs_to_canonical[valid].max().item()) >= n_canonical:
            raise ValueError("obs_to_canonical contains out-of-range canonical ids")
        if torch.any(self.association_weight < 0):
            raise ValueError("association_weight must be non-negative")
        metadata_obs_ids = self.frame_input.metadata.get("obs_ids")
        if metadata_obs_ids is not None:
            metadata_obs_ids = metadata_obs_ids.to(device=self.merged_obs_ids.device)
            if metadata_obs_ids.shape != self.merged_obs_ids.shape:
                raise ValueError("frame_input metadata obs_ids must align with merged_obs_ids")
            if not torch.equal(metadata_obs_ids.long(), self.merged_obs_ids):
                raise ValueError("frame_input metadata obs_ids do not match merged_obs_ids")
        if self.canonical_feature_target is not None and self.canonical_feature_target.target.shape[0] != n_canonical:
            raise ValueError("canonical_feature_target must align with canonical_input")
        if self.canonical_position_target is not None and self.canonical_position_target.target.shape[0] != n_canonical:
            raise ValueError("canonical_position_target must align with canonical_input")


@dataclass
class PretrainLossConfig:
    """Weights and thresholds for the currently implemented SSL objectives."""

    f2c_weight: float = 1.0
    sonata_weight: float = 0.0
    contrast_weight: float = 0.0
    feature_weight: float = 0.0
    position_weight: float = 0.0
    lam3c_noise_weight: float = 0.0
    lam3c_laplacian_weight: float = 0.0
    f2c_ignore_weight_below: float = 0.0
    sonata_student_temp: float = 0.1
    sonata_teacher_temp: float = 0.05
    contrast_temperature: float = 0.1
    contrast_min_support_count: int = 2
    feature_min_weight: float = 0.0
    position_min_weight: float = 0.0
    position_beta: float = 0.05
    lam3c_noise_jitter_std: float = 0.01
    lam3c_laplacian_k: int = 8
    lam3c_sigma_x: float = 0.1
    lam3c_sigma_n: float = 0.5
    lam3c_sigma_c: float = 0.2


@dataclass
class PretrainLossOutput:
    total: torch.Tensor
    terms: dict[str, torch.Tensor]
    weights: dict[str, float]

    def detached_terms(self) -> dict[str, float]:
        return {name: float(value.detach().item()) for name, value in self.terms.items()}


def build_pretrain_batch(
    sample: PretrainSample,
    include_normal: bool = False,
    feature_kind: FeatureKind | None = None,
    feature_tracked_only: bool = True,
    position_target: bool = False,
    position_image_size: tuple[int, int] | None = None,
    position_tracked_only: bool = True,
    metadata: dict[str, object] | None = None,
) -> PretrainBatch:
    """Package a geometry sample for canonical and frame-side PTv3 forwards."""
    common_metadata = dict(metadata or {})
    canonical_input = canonical_cloud_to_pt_input(
        sample.canonical_cloud,
        include_normal=include_normal,
        metadata={"input_type": "canonical_cloud", **common_metadata},
    )
    frame_input = pretrain_sample_frames_to_pt_input(
        sample,
        metadata=common_metadata,
    )
    feature_target = None
    if feature_kind is not None:
        feature_target = build_canonical_feature_target(
            sample.canonical_cloud,
            sample.frame_pointmaps,
            feature_kind=feature_kind,
            tracked_only=feature_tracked_only,
        )
    position = None
    if position_target:
        position = build_canonical_position_target(
            sample.canonical_cloud,
            sample.frame_pointmaps,
            image_size=position_image_size,
            tracked_only=position_tracked_only,
        )
    return PretrainBatch(
        canonical_input=canonical_input,
        frame_input=frame_input,
        obs_to_canonical=sample.obs_to_canonical.clone(),
        association_weight=sample.association_weight.clone(),
        merged_obs_ids=sample.merged_obs_ids.clone(),
        sample=sample,
        canonical_feature_target=feature_target,
        canonical_position_target=position,
        diagnostics=dict(sample.diagnostics),
    )


def compute_pretrain_losses(
    batch: PretrainBatch,
    *,
    frame_logits: torch.Tensor | None = None,
    canonical_teacher_probs: torch.Tensor | None = None,
    canonical_student_logits: torch.Tensor | None = None,
    canonical_teacher_logits: torch.Tensor | None = None,
    frame_embeddings: torch.Tensor | None = None,
    canonical_embeddings: torch.Tensor | None = None,
    noisy_canonical_embeddings: torch.Tensor | None = None,
    canonical_feature_pred: torch.Tensor | None = None,
    canonical_position_pred: torch.Tensor | None = None,
    config: PretrainLossConfig | None = None,
) -> PretrainLossOutput:
    """Combine enabled SSL losses using already-computed model outputs."""
    config = config or PretrainLossConfig()
    terms: dict[str, torch.Tensor] = {}
    weights: dict[str, float] = {}

    if config.f2c_weight > 0:
        if frame_logits is None or canonical_teacher_probs is None:
            raise ValueError("f2c loss requires frame_logits and canonical_teacher_probs")
        _validate_first_dim(frame_logits, batch.frame_input.coord.shape[0], "frame_logits")
        _validate_first_dim(canonical_teacher_probs, batch.canonical_input.coord.shape[0], "canonical_teacher_probs")
        terms["f2c"] = weighted_frame_to_canonical_loss(
            frame_logits=frame_logits,
            canonical_probs=canonical_teacher_probs,
            obs_to_canonical=batch.obs_to_canonical.to(device=frame_logits.device),
            weights=batch.association_weight.to(device=frame_logits.device, dtype=frame_logits.dtype),
            ignore_weight_below=config.f2c_ignore_weight_below,
        )
        weights["f2c"] = float(config.f2c_weight)

    if config.sonata_weight > 0:
        if canonical_student_logits is None or canonical_teacher_logits is None:
            raise ValueError("sonata loss requires canonical_student_logits and canonical_teacher_logits")
        _validate_first_dim(canonical_student_logits, batch.canonical_input.coord.shape[0], "canonical_student_logits")
        _validate_first_dim(canonical_teacher_logits, batch.canonical_input.coord.shape[0], "canonical_teacher_logits")
        if canonical_student_logits.shape[1] != canonical_teacher_logits.shape[1]:
            raise ValueError("canonical student and teacher logits must have the same prototype count")
        terms["sonata"] = prototype_cross_entropy(
            student_logits=canonical_student_logits,
            teacher_logits=canonical_teacher_logits,
            student_temp=config.sonata_student_temp,
            teacher_temp=config.sonata_teacher_temp,
        )
        weights["sonata"] = float(config.sonata_weight)

    if config.contrast_weight > 0:
        if frame_embeddings is None:
            raise ValueError("contrast loss requires frame_embeddings")
        _validate_first_dim(frame_embeddings, batch.frame_input.coord.shape[0], "frame_embeddings")
        terms["contrast"] = track_multiview_contrast_loss(
            embeddings=frame_embeddings,
            obs_ids=batch.merged_obs_ids.to(device=frame_embeddings.device),
            tracks=batch.sample.tracks,
            temperature=config.contrast_temperature,
            min_support_count=config.contrast_min_support_count,
        )
        weights["contrast"] = float(config.contrast_weight)

    if config.feature_weight > 0:
        if canonical_feature_pred is None or batch.canonical_feature_target is None:
            raise ValueError("feature loss requires canonical_feature_pred and a batch feature target")
        _validate_first_dim(canonical_feature_pred, batch.canonical_input.coord.shape[0], "canonical_feature_pred")
        terms["feature"] = canonical_feature_cosine_loss(
            pred=canonical_feature_pred,
            target=batch.canonical_feature_target,
            min_weight=config.feature_min_weight,
        )
        weights["feature"] = float(config.feature_weight)

    if config.position_weight > 0:
        if canonical_position_pred is None or batch.canonical_position_target is None:
            raise ValueError("position loss requires canonical_position_pred and a batch position target")
        _validate_first_dim(canonical_position_pred, batch.canonical_input.coord.shape[0], "canonical_position_pred")
        terms["position"] = canonical_position_smooth_l1_loss(
            pred=canonical_position_pred,
            target=batch.canonical_position_target,
            min_weight=config.position_min_weight,
            beta=config.position_beta,
        )
        weights["position"] = float(config.position_weight)

    if config.lam3c_noise_weight > 0:
        if canonical_embeddings is None or noisy_canonical_embeddings is None:
            raise ValueError("LAM3C noise loss requires canonical_embeddings and noisy_canonical_embeddings")
        _validate_first_dim(canonical_embeddings, batch.canonical_input.coord.shape[0], "canonical_embeddings")
        _validate_first_dim(noisy_canonical_embeddings, batch.canonical_input.coord.shape[0], "noisy_canonical_embeddings")
        terms["lam3c_noise"] = noise_consistency_loss(canonical_embeddings, noisy_canonical_embeddings)
        weights["lam3c_noise"] = float(config.lam3c_noise_weight)

    if config.lam3c_laplacian_weight > 0:
        if canonical_embeddings is None:
            raise ValueError("LAM3C Laplacian loss requires canonical_embeddings")
        _validate_first_dim(canonical_embeddings, batch.canonical_input.coord.shape[0], "canonical_embeddings")
        normal = None
        if batch.sample.canonical_cloud.normal is not None:
            normal = batch.sample.canonical_cloud.normal.to(device=canonical_embeddings.device, dtype=canonical_embeddings.dtype)
            if normal.shape[0] != canonical_embeddings.shape[0]:
                normal = None
        terms["lam3c_laplacian"] = boundary_aware_laplacian_loss(
            coord=batch.canonical_input.coord.to(device=canonical_embeddings.device),
            feat=canonical_embeddings,
            normal=normal,
            color=batch.canonical_input.feat[:, :3].to(device=canonical_embeddings.device),
            k=config.lam3c_laplacian_k,
            sigma_x=config.lam3c_sigma_x,
            sigma_n=config.lam3c_sigma_n,
            sigma_c=config.lam3c_sigma_c,
        )
        weights["lam3c_laplacian"] = float(config.lam3c_laplacian_weight)

    if not terms:
        raise ValueError("at least one pretraining objective weight must be positive")

    total: torch.Tensor | None = None
    for name, term in terms.items():
        weighted = term * weights[name]
        total = weighted if total is None else total + weighted
    assert total is not None
    return PretrainLossOutput(total=total, terms=terms, weights=weights)


def _validate_first_dim(tensor: torch.Tensor, expected: int, name: str) -> None:
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be [N,C]")
    if int(tensor.shape[0]) != int(expected):
        raise ValueError(f"{name} first dimension must be {expected}, got {int(tensor.shape[0])}")
