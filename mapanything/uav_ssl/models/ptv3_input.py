"""PTv3 input records for canonical clouds, frame pointmaps, and Sonata views."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from mapanything.uav_ssl.datasets.point_record import CanonicalCloud, Pointmap
from mapanything.uav_ssl.datasets.pretrain_sample import PretrainSample
from mapanything.uav_ssl.ssl.sonata_views import SonataView


@dataclass
class PTInput:
    coord: torch.Tensor
    feat: torch.Tensor
    offset: torch.Tensor
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.coord = self.coord.float()
        self.feat = self.feat.float()
        self.offset = self.offset.long()

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {"coord": self.coord, "feat": self.feat, "offset": self.offset}


def canonical_cloud_to_pt_input(
    cloud: CanonicalCloud,
    include_normal: bool = False,
    metadata: dict[str, object] | None = None,
) -> PTInput:
    feats = [cloud.rgb.float()]
    if include_normal:
        if cloud.normal is None:
            raise ValueError("include_normal requires cloud.normal")
        feats.append(cloud.normal.float())
    return PTInput(
        coord=cloud.xyz.float(),
        feat=torch.cat(feats, dim=-1),
        offset=torch.tensor([len(cloud)], dtype=torch.long, device=cloud.xyz.device),
        metadata=dict(metadata or {}),
    )


def pointmap_to_pt_input(
    pointmap: Pointmap,
    include_normal: bool = False,
    metadata: dict[str, object] | None = None,
) -> PTInput:
    feat = pointmap.rgb.float()
    if include_normal:
        feat = torch.cat([feat, torch.zeros_like(pointmap.xyz)], dim=-1)
    meta = {"obs_ids": pointmap.obs_id.clone()}
    if len(pointmap) > 0:
        meta["view_id"] = int(pointmap.view_id[0].item())
    meta.update(dict(metadata or {}))
    return PTInput(
        coord=pointmap.xyz.float(),
        feat=feat,
        offset=torch.tensor([len(pointmap)], dtype=torch.long, device=pointmap.xyz.device),
        metadata=meta,
    )


def batch_pt_inputs(items: list[PTInput], metadata: dict[str, object] | None = None) -> PTInput:
    if not items:
        raise ValueError("items must be non-empty")
    coord = torch.cat([item.coord for item in items], dim=0)
    feat = torch.cat([item.feat for item in items], dim=0)
    counts = torch.tensor([item.coord.shape[0] for item in items], dtype=torch.long, device=coord.device)
    meta = {"batch_size": len(items), "items": [dict(item.metadata) for item in items]}
    meta.update(dict(metadata or {}))
    return PTInput(coord=coord, feat=feat, offset=torch.cumsum(counts, dim=0), metadata=meta)


def pretrain_sample_frames_to_pt_input(sample: PretrainSample, metadata: dict[str, object] | None = None) -> PTInput:
    items = [pointmap_to_pt_input(pointmap) for pointmap in sample.frame_pointmaps]
    batched = batch_pt_inputs(items, metadata={"input_type": "frame_pointmaps", **dict(metadata or {})})
    batched.metadata["obs_ids"] = sample.merged_obs_ids.clone()
    return batched


def sonata_view_to_pt_input(
    view: SonataView,
    cloud: CanonicalCloud | None = None,
    include_normal: bool = False,
    metadata: dict[str, object] | None = None,
) -> PTInput:
    feats = [view.feat.float()]
    if include_normal:
        if cloud is None or cloud.normal is None:
            raise ValueError("include_normal requires cloud.normal")
        feats.append(cloud.normal[view.indices].float())
    meta = {"view_type": view.view_type, "indices": view.indices.clone(), "mask": view.mask.clone()}
    meta.update(dict(metadata or {}))
    return PTInput(
        coord=view.coord.float(),
        feat=torch.cat(feats, dim=-1),
        offset=torch.tensor([view.coord.shape[0]], dtype=torch.long, device=view.coord.device),
        metadata=meta,
    )
