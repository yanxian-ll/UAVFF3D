"""Direct multi-view contrast baselines."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mapanything.uav_ssl.geometry.track_builder import Track


def build_track_targets(obs_ids: torch.Tensor, tracks: list[Track], min_support_count: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.full_like(obs_ids.long(), -1)
    weights = torch.zeros(obs_ids.shape, dtype=torch.float32, device=obs_ids.device)
    row = {int(obs_id): idx for idx, obs_id in enumerate(obs_ids.cpu().tolist())}
    label = 0
    for track in tracks:
        if track.support_count < min_support_count:
            continue
        matched = [row[int(obs_id)] for obs_id in track.obs_ids if int(obs_id) in row]
        if len(matched) < 2:
            continue
        labels[matched] = label
        weights[matched] = float(track.mean_weight)
        label += 1
    return labels, weights


def track_supcon_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor | None = None,
    temperature: float = 0.1,
) -> torch.Tensor:
    feat = F.normalize(embeddings, dim=-1)
    labels = labels.to(device=embeddings.device)
    valid = labels >= 0
    if weights is None:
        weights = torch.ones(labels.shape, dtype=embeddings.dtype, device=embeddings.device)
    else:
        weights = weights.to(device=embeddings.device, dtype=embeddings.dtype)
    sim = feat @ feat.t() / temperature
    eye = torch.eye(labels.numel(), dtype=torch.bool, device=embeddings.device)
    positive = (labels[:, None] == labels[None, :]) & valid[:, None] & valid[None, :] & ~eye
    denom_mask = valid[:, None] & valid[None, :] & ~eye
    if not torch.any(positive):
        return embeddings.sum() * 0.0
    sim = sim.masked_fill(~denom_mask, -float("inf"))
    log_prob = sim - torch.logsumexp(sim, dim=-1, keepdim=True)
    pos_count = positive.sum(dim=-1)
    per = -(log_prob.masked_fill(~positive, 0.0).sum(dim=-1) / pos_count.clamp_min(1))
    anchor_valid = pos_count > 0
    anchor_weight = weights[anchor_valid]
    return (per[anchor_valid] * anchor_weight).sum() / anchor_weight.sum().clamp_min(1e-8)


def track_multiview_contrast_loss(
    embeddings: torch.Tensor,
    obs_ids: torch.Tensor,
    tracks: list[Track],
    temperature: float = 0.1,
    min_support_count: int = 2,
) -> torch.Tensor:
    labels, weights = build_track_targets(obs_ids, tracks, min_support_count=min_support_count)
    return track_supcon_loss(embeddings, labels.to(embeddings.device), weights.to(embeddings.device), temperature=temperature)


def point_info_nce(anchor: torch.Tensor, positive: torch.Tensor, negatives: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)
    negatives = F.normalize(negatives, dim=-1)
    logits = torch.cat([(anchor * positive).sum(dim=-1, keepdim=True), anchor @ negatives.t()], dim=-1) / temperature
    labels = torch.zeros(anchor.shape[0], dtype=torch.long, device=anchor.device)
    return F.cross_entropy(logits, labels)
