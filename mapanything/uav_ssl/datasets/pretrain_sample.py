"""Pretraining sample assembly, serialization, and PTv3 target tensors."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from mapanything.uav_ssl.datasets.point_record import CanonicalCloud, Pointmap
from mapanything.uav_ssl.datasets.vggt_cache import VGGTCache
from mapanything.uav_ssl.eval.correspondence_metrics import summarize_pilot0_geometry
from mapanything.uav_ssl.geometry.correspondence import (
    build_all_pair_edges,
    CorrespondenceConfig,
    PairEdge,
)
from mapanything.uav_ssl.geometry.pointmap import build_pointmaps_from_cache
from mapanything.uav_ssl.geometry.postprocess import (
    postprocess_canonical_cloud,
    PostprocessConfig,
)
from mapanything.uav_ssl.geometry.robust_fusion import (
    fuse_tracks_to_canonical,
    FusionConfig,
)
from mapanything.uav_ssl.geometry.track_builder import (
    build_tracks,
    Track,
    TrackBuilderConfig,
)


@dataclass(slots=True)
class PointmapBuildConfig:
    stride: int = 4
    conf_min: float = 0.0
    border: int = 1
    depth_grad_max: float | None = None


@dataclass(slots=True)
class PretrainSample:
    frame_pointmaps: list[Pointmap]
    canonical_cloud: CanonicalCloud
    tracks: list[Track]
    edges: list[PairEdge] = field(default_factory=list)
    obs_to_canonical: torch.Tensor | None = None
    association_weight: torch.Tensor | None = None
    merged_obs_ids: torch.Tensor | None = None
    canonical_transform: dict[str, torch.Tensor] = field(default_factory=dict)
    diagnostics: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        merged = self.merged_pointmap
        if self.merged_obs_ids is None:
            self.merged_obs_ids = merged.obs_id.clone()
        if self.obs_to_canonical is None or self.association_weight is None:
            self.obs_to_canonical, self.association_weight = build_f2c_tensors(merged, self.canonical_cloud)
        self.obs_to_canonical = self.obs_to_canonical.long()
        self.association_weight = self.association_weight.float()
        self.merged_obs_ids = self.merged_obs_ids.long()
        self.validate()

    @property
    def merged_pointmap(self) -> Pointmap:
        return Pointmap.concat(self.frame_pointmaps)

    def validate(self) -> None:
        n = int(self.merged_obs_ids.numel())
        if self.obs_to_canonical.shape != (n,):
            raise ValueError("obs_to_canonical must align with merged observations")
        if self.association_weight.shape != (n,):
            raise ValueError("association_weight must align with merged observations")
        valid = self.obs_to_canonical >= 0
        if torch.any(valid) and int(self.obs_to_canonical[valid].max().item()) >= len(self.canonical_cloud):
            raise ValueError("obs_to_canonical contains invalid canonical ids")


def build_f2c_tensors(pointmap: Pointmap, cloud: CanonicalCloud) -> tuple[torch.Tensor, torch.Tensor]:
    obs_to_canonical = torch.full((len(pointmap),), -1, dtype=torch.long, device=pointmap.obs_id.device)
    association_weight = torch.zeros((len(pointmap),), dtype=pointmap.xyz.dtype, device=pointmap.obs_id.device)
    row_by_obs = {int(obs_id): idx for idx, obs_id in enumerate(pointmap.obs_id.cpu().tolist())}
    for canonical_id, provenance in enumerate(cloud.canonical_to_obs):
        for _view_id, _pixel_xy, obs_id, weight in provenance:
            row = row_by_obs.get(int(obs_id))
            if row is None:
                continue
            obs_to_canonical[row] = int(canonical_id)
            association_weight[row] = max(float(weight), float(association_weight[row].item()))
    return obs_to_canonical, association_weight


def _rebuild_cloud_maps_after_postprocess(cloud: CanonicalCloud) -> CanonicalCloud:
    obs_to_canonical: dict[int, int] = {}
    for cid, provenance in enumerate(cloud.canonical_to_obs):
        for _view_id, _pixel, obs_id, _weight in provenance:
            obs_to_canonical[int(obs_id)] = cid
    return CanonicalCloud(
        xyz=cloud.xyz,
        rgb=cloud.rgb,
        confidence=cloud.confidence,
        support_count=cloud.support_count,
        residual=cloud.residual,
        obs_to_canonical=obs_to_canonical,
        canonical_to_obs=cloud.canonical_to_obs,
        normal=cloud.normal,
    )


def build_pretrain_sample_from_cache(
    cache: VGGTCache,
    pointmap_cfg: PointmapBuildConfig | None = None,
    correspondence_cfg: CorrespondenceConfig | None = None,
    track_cfg: TrackBuilderConfig | None = None,
    fusion_cfg: FusionConfig | None = None,
    postprocess_cfg: PostprocessConfig | None = None,
) -> PretrainSample:
    pointmap_cfg = pointmap_cfg or PointmapBuildConfig()
    pointmaps = build_pointmaps_from_cache(
        cache,
        stride=pointmap_cfg.stride,
        conf_min=pointmap_cfg.conf_min,
        border=pointmap_cfg.border,
        depth_grad_max=pointmap_cfg.depth_grad_max,
    )
    edges = build_all_pair_edges(pointmaps, cache, cfg=correspondence_cfg)
    tracks = build_tracks(edges, pointmaps, cfg=track_cfg)
    cloud = fuse_tracks_to_canonical(tracks, pointmaps, cfg=fusion_cfg)
    canonical_transform: dict[str, torch.Tensor] = {}
    diagnostics = summarize_pilot0_geometry(edges, pointmaps, tracks, cloud)
    if postprocess_cfg is not None:
        result = postprocess_canonical_cloud(cloud, cfg=postprocess_cfg)
        cloud = _rebuild_cloud_maps_after_postprocess(result.cloud)
        canonical_transform = result.transform
        diagnostics["postprocess"] = result.diagnostics
    merged = Pointmap.concat(pointmaps)
    obs_to_canonical, association_weight = build_f2c_tensors(merged, cloud)
    return PretrainSample(
        frame_pointmaps=pointmaps,
        canonical_cloud=cloud,
        tracks=tracks,
        edges=edges,
        obs_to_canonical=obs_to_canonical,
        association_weight=association_weight,
        merged_obs_ids=merged.obs_id.clone(),
        canonical_transform=canonical_transform,
        diagnostics=diagnostics,
    )


def save_pretrain_sample(sample: PretrainSample, path: str | Path) -> None:
    torch.save(sample, Path(path))


def load_pretrain_sample(path: str | Path) -> PretrainSample:
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def canonical_cloud_to_pt_input(cloud: CanonicalCloud, use_normal: bool = False) -> dict[str, torch.Tensor]:
    from mapanything.uav_ssl.models.ptv3_input import (
        canonical_cloud_to_pt_input as _convert,
    )

    return _convert(cloud, include_normal=use_normal).as_dict()


def pointmap_to_pt_input(pointmap: Pointmap, use_normal: bool = False) -> dict[str, torch.Tensor]:
    from mapanything.uav_ssl.models.ptv3_input import pointmap_to_pt_input as _convert

    return _convert(pointmap, include_normal=use_normal).as_dict()
