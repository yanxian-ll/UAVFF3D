"""Representation probing helpers for point-cloud segmentation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class SegmentationMetrics:
    overall_accuracy: float
    mean_iou: float
    mean_class_accuracy: float
    iou: list[float]
    class_accuracy: list[float]
    support: list[int]

    def as_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


class LinearProbe(nn.Module):
    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.classifier(feat)


def confusion_matrix(pred: torch.Tensor, labels: torch.Tensor, num_classes: int, ignore_index: int = -100) -> torch.Tensor:
    valid = labels != ignore_index
    conf = torch.zeros((num_classes, num_classes), dtype=torch.long, device=labels.device)
    for gt, pd in zip(labels[valid].long(), pred[valid].long()):
        if 0 <= int(gt) < num_classes and 0 <= int(pd) < num_classes:
            conf[int(gt), int(pd)] += 1
    return conf


def metrics_from_confusion(confusion: torch.Tensor) -> SegmentationMetrics:
    conf = confusion.float()
    tp = conf.diag()
    support = conf.sum(dim=1)
    pred_count = conf.sum(dim=0)
    union = support + pred_count - tp
    iou = torch.where(union > 0, tp / union.clamp_min(1), torch.zeros_like(tp))
    acc = torch.where(support > 0, tp / support.clamp_min(1), torch.zeros_like(tp))
    overall = tp.sum() / conf.sum().clamp_min(1)
    present_iou = iou[support > 0]
    present_acc = acc[support > 0]
    return SegmentationMetrics(
        overall_accuracy=float(overall.item()),
        mean_iou=float(present_iou.mean().item()) if present_iou.numel() else 0.0,
        mean_class_accuracy=float(present_acc.mean().item()) if present_acc.numel() else 0.0,
        iou=[float(v) for v in iou.cpu().tolist()],
        class_accuracy=[float(v) for v in acc.cpu().tolist()],
        support=[int(v) for v in support.long().cpu().tolist()],
    )


def evaluate_linear_probe(logits: torch.Tensor, labels: torch.Tensor, num_classes: int, ignore_index: int = -100) -> SegmentationMetrics:
    return metrics_from_confusion(confusion_matrix(logits.argmax(dim=-1), labels, num_classes, ignore_index=ignore_index))


def fit_linear_probe(embeddings: torch.Tensor, labels: torch.Tensor, num_classes: int, steps: int = 100, lr: float = 0.1) -> LinearProbe:
    probe = LinearProbe(embeddings.shape[-1], num_classes).to(embeddings.device)
    opt = torch.optim.SGD(probe.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(probe(embeddings.detach()), labels.long())
        loss.backward()
        opt.step()
    return probe


@torch.no_grad()
def extract_frozen_embeddings(model: nn.Module, pt_input) -> torch.Tensor:
    was_training = model.training
    model.eval()
    out = model(pt_input)
    emb = out.embedding if hasattr(out, "embedding") else out
    if was_training:
        model.train()
    return emb.detach()


def probe_accuracy(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> float:
    valid = labels != ignore_index
    if not torch.any(valid):
        return 0.0
    return float((logits.argmax(dim=-1)[valid] == labels[valid]).float().mean().item())
