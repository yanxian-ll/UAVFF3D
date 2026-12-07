"""Frame-to-canonical prototype distillation losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def weighted_frame_to_canonical_loss(
    frame_logits: torch.Tensor,
    canonical_probs: torch.Tensor,
    obs_to_canonical: torch.Tensor,
    weights: torch.Tensor,
    ignore_weight_below: float = 0.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Weighted cross entropy from canonical teacher prototypes to frame logits.

    ``canonical_probs`` is treated as a stop-gradient teacher target.
    """
    if frame_logits.ndim != 2 or canonical_probs.ndim != 2:
        raise ValueError("frame_logits and canonical_probs must be [N,C] and [M,C]")
    if obs_to_canonical.shape != frame_logits.shape[:1]:
        raise ValueError("obs_to_canonical must be [N]")
    valid = (
        (obs_to_canonical >= 0)
        & (obs_to_canonical < canonical_probs.shape[0])
        & (weights > ignore_weight_below)
    )
    if not torch.any(valid):
        return frame_logits.sum() * 0.0
    log_probs = F.log_softmax(frame_logits[valid], dim=-1)
    targets = canonical_probs.detach()[obs_to_canonical[valid].long()]
    per_obs = -(targets * log_probs).sum(dim=-1)
    valid_weights = weights[valid].float()
    return (per_obs * valid_weights).sum() / (valid_weights.sum() + eps)
