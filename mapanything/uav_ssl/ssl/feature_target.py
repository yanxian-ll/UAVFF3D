"""VGGT dense/patch feature targets aggregated through provenance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from mapanything.uav_ssl.datasets.point_record import CanonicalCloud, Pointmap

FeatureKind = Literal["dense", "patch"]


@dataclass
class CanonicalFeatureTarget:
    target: torch.Tensor
    valid: torch.Tensor
    weight: torch.Tensor
    feature_kind: FeatureKind


def _obs_feature_lookup(pointmaps: list[Pointmap], feature_kind: FeatureKind) -> dict[int, torch.Tensor]:
    lookup: dict[int, torch.Tensor] = {}
    for pointmap in pointmaps:
        feat = pointmap.dense_feat if feature_kind == "dense" else pointmap.patch_feat
        if feat is None:
            continue
        for idx, obs_id in enumerate(pointmap.obs_id.cpu().tolist()):
            lookup[int(obs_id)] = feat[idx].float()
    return lookup


def build_canonical_feature_target(
    cloud: CanonicalCloud,
    pointmaps: list[Pointmap],
    feature_kind: FeatureKind = "dense",
    tracked_only: bool = True,
) -> CanonicalFeatureTarget:
    lookup = _obs_feature_lookup(pointmaps, feature_kind)
    feat_dim = 0
    if lookup:
        feat_dim = next(iter(lookup.values())).numel()
    device = cloud.xyz.device
    target = torch.empty((len(cloud), feat_dim), device=device)
    valid = torch.zeros(len(cloud), dtype=torch.bool, device=device)
    weight_out = torch.zeros(len(cloud), dtype=cloud.xyz.dtype, device=device)
    if feat_dim == 0:
        return CanonicalFeatureTarget(target=target, valid=valid, weight=weight_out, feature_kind=feature_kind)
    target.zero_()
    for cid, provenance in enumerate(cloud.canonical_to_obs):
        if tracked_only and len(provenance) < 2:
            continue
        feats = []
        weights = []
        for _view_id, _pixel, obs_id, weight in provenance:
            feat = lookup.get(int(obs_id))
            if feat is not None:
                feats.append(feat.to(device=device, dtype=target.dtype))
                weights.append(float(weight))
        if not feats:
            continue
        f = torch.stack(feats)
        w = torch.tensor(weights, device=device, dtype=target.dtype).clamp_min(1e-8)
        target[cid] = (f * w[:, None]).sum(dim=0) / w.sum()
        valid[cid] = True
        weight_out[cid] = w.mean()
    return CanonicalFeatureTarget(target=target, valid=valid, weight=weight_out, feature_kind=feature_kind)


def canonical_feature_cosine_loss(
    pred: torch.Tensor,
    target: CanonicalFeatureTarget,
    min_weight: float = 0.0,
) -> torch.Tensor:
    valid = target.valid.to(device=pred.device)
    if target.target.numel() == 0:
        return pred.sum() * 0.0
    valid = valid & (target.weight.to(device=pred.device) > min_weight)
    if not torch.any(valid):
        return pred.sum() * 0.0
    loss = 1.0 - F.cosine_similarity(pred[valid], target.target.to(pred.device).detach()[valid], dim=-1)
    weights = target.weight.to(device=pred.device, dtype=pred.dtype)[valid]
    return (loss * weights).sum() / weights.sum().clamp_min(1e-8)
