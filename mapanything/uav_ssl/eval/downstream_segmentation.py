"""Downstream segmentation reports for UAV point-cloud evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from mapanything.uav_ssl.eval.representation_probe import (
    confusion_matrix,
    metrics_from_confusion,
    SegmentationMetrics,
)


@dataclass
class DownstreamSegmentationReport:
    metrics: SegmentationMetrics
    class_groups: dict[str, dict[str, float | int]] = field(default_factory=dict)
    buckets: dict[str, SegmentationMetrics] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "metrics": self.metrics.as_dict(),
            "class_groups": self.class_groups,
            "buckets": {name: metrics.as_dict() for name, metrics in self.buckets.items()},
        }


def summarize_class_groups(metrics: SegmentationMetrics, class_groups: dict[str, list[int]]) -> dict[str, dict[str, float | int]]:
    out = {}
    n = len(metrics.support)
    for name, classes in class_groups.items():
        valid = [cls for cls in classes if 0 <= int(cls) < n]
        support = sum(metrics.support[cls] for cls in valid)
        ious = [metrics.iou[cls] for cls in valid if metrics.support[cls] > 0]
        out[name] = {
            "num_classes": len(valid),
            "support": int(support),
            "mean_iou": float(sum(ious) / len(ious)) if ious else 0.0,
        }
    return out


def _bucket_mask(selector: torch.Tensor | list[int], n: int, device: torch.device) -> torch.Tensor:
    if not torch.is_tensor(selector):
        selector = torch.tensor(selector, device=device)
    selector = selector.to(device=device)
    if selector.dtype == torch.bool:
        return selector
    mask = torch.zeros(n, dtype=torch.bool, device=device)
    mask[selector.long()] = True
    return mask


def build_downstream_segmentation_report(
    pred: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    class_groups: dict[str, list[int]] | None = None,
    buckets: dict[str, torch.Tensor | list[int]] | None = None,
    ignore_index: int = -100,
) -> DownstreamSegmentationReport:
    metrics = metrics_from_confusion(confusion_matrix(pred, labels, num_classes, ignore_index=ignore_index))
    group_summary = summarize_class_groups(metrics, class_groups or {})
    bucket_metrics = {}
    for name, selector in (buckets or {}).items():
        mask = _bucket_mask(selector, labels.numel(), labels.device)
        bucket_metrics[name] = metrics_from_confusion(confusion_matrix(pred[mask], labels[mask], num_classes, ignore_index=ignore_index))
    return DownstreamSegmentationReport(metrics=metrics, class_groups=group_summary, buckets=bucket_metrics)


def make_fractional_label_mask(
    labels: torch.Tensor,
    fraction: float,
    num_classes: int,
    min_per_class: int = 1,
    generator: torch.Generator | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    mask = torch.zeros(labels.shape, dtype=torch.bool, device=labels.device)
    for cls in range(num_classes):
        idx = torch.nonzero(labels == cls, as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        k = min(idx.numel(), max(min_per_class, int(idx.numel() * fraction)))
        perm = torch.randperm(idx.numel(), device=labels.device, generator=generator)[:k]
        mask[idx[perm]] = True
    mask[labels == ignore_index] = False
    return mask


def make_quantile_buckets(
    values: torch.Tensor,
    prefix: str,
    num_buckets: int,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    valid = torch.ones(values.shape, dtype=torch.bool, device=values.device) if valid_mask is None else valid_mask.bool().to(values.device)
    vals = values[valid]
    if vals.numel() == 0:
        return {f"{prefix}_q{i}": torch.zeros_like(valid) for i in range(num_buckets)}
    order = torch.argsort(vals)
    valid_idx = torch.nonzero(valid, as_tuple=False).flatten()[order]
    buckets = {}
    splits = torch.linspace(0, valid_idx.numel(), num_buckets + 1).round().long()
    for i in range(num_buckets):
        mask = torch.zeros_like(valid)
        mask[valid_idx[splits[i] : splits[i + 1]]] = True
        buckets[f"{prefix}_q{i}"] = mask
    return buckets


def segmentation_scores(logits: torch.Tensor, labels: torch.Tensor, num_classes: int, ignore_index: int = -100) -> dict[str, float]:
    metrics = metrics_from_confusion(confusion_matrix(logits.argmax(dim=-1), labels, num_classes, ignore_index=ignore_index))
    return {"mIoU": metrics.mean_iou, "mean_class_accuracy": metrics.mean_class_accuracy, "overall_accuracy": metrics.overall_accuracy}
