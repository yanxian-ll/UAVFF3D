"""Lightweight Sonata-style prototype helpers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@torch.no_grad()
def sinkhorn_knopp(logits: torch.Tensor, iterations: int = 3, eps: float = 0.05) -> torch.Tensor:
    q = torch.exp(logits / eps).t()
    q = q / q.sum().clamp_min(1e-8)
    k, b = q.shape
    for _ in range(iterations):
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
        q = q / k
        q = q / q.sum(dim=0, keepdim=True).clamp_min(1e-8)
        q = q / b
    return (q * b).t()


def prototype_cross_entropy(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.05,
) -> torch.Tensor:
    teacher_q = sinkhorn_knopp(teacher_logits.detach(), eps=teacher_temp)
    student_logp = F.log_softmax(student_logits / student_temp, dim=-1)
    return -(teacher_q * student_logp).sum(dim=-1).mean()


@dataclass
class PrototypeAssignmentStats:
    num_prototypes: int
    dead_prototypes: int
    min_usage: float
    max_usage: float
    perplexity: float

    def as_dict(self) -> dict[str, float | int]:
        return self.__dict__.copy()


@torch.no_grad()
def prototype_assignment_stats(logits: torch.Tensor) -> PrototypeAssignmentStats:
    probs = torch.softmax(logits, dim=-1)
    usage = probs.mean(dim=0)
    entropy = -(usage * usage.clamp_min(1e-8).log()).sum()
    return PrototypeAssignmentStats(
        num_prototypes=int(logits.shape[-1]),
        dead_prototypes=int((usage < 1e-6).sum().item()),
        min_usage=float(usage.min().item()),
        max_usage=float(usage.max().item()),
        perplexity=float(torch.exp(entropy).item()),
    )


def masked_feature_reconstruction(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not torch.any(mask):
        return pred.sum() * 0.0
    return F.smooth_l1_loss(pred[mask], target.detach()[mask])
