"""Epoch loop for UAV SSL batches."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from mapanything.uav_ssl.models.ema import EMATeacher
from mapanything.uav_ssl.ssl.pretrain_objective import PretrainBatch, PretrainLossConfig
from mapanything.uav_ssl.ssl.pretrain_step import (
    PretrainStepOutput,
    uav_ssl_pretrain_step,
)


@dataclass
class PretrainEpochOutput:
    num_steps: int
    mean_loss: float
    mean_loss_terms: dict[str, float]
    loss_weights: dict[str, float]
    mean_ema: dict[str, float]
    mean_diagnostics: dict[str, object]
    step_outputs: list[PretrainStepOutput] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "num_steps": self.num_steps,
            "mean_loss": self.mean_loss,
            "mean_loss_terms": self.mean_loss_terms,
            "loss_weights": self.loss_weights,
            "mean_ema": self.mean_ema,
            "mean_diagnostics": self.mean_diagnostics,
        }


def _mean_dict(dicts: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for item in dicts for key in item})
    return {key: sum(float(item.get(key, 0.0)) for item in dicts) / max(len(dicts), 1) for key in keys}


def run_uav_ssl_pretrain_epoch(
    student,
    teacher: EMATeacher,
    batches: list[PretrainBatch],
    optimizer: torch.optim.Optimizer,
    loss_config: PretrainLossConfig,
    ema_momentum: float | None = None,
    grad_clip_norm: float | None = None,
    keep_step_outputs: bool = False,
) -> PretrainEpochOutput:
    if not batches:
        raise ValueError("at least one batch is required")
    was_training = student.training
    student.train()
    step_outputs = []
    all_outputs = []
    for batch in batches:
        out = uav_ssl_pretrain_step(
            student=student,
            teacher=teacher,
            batch=batch,
            optimizer=optimizer,
            loss_config=loss_config,
            ema_momentum=ema_momentum,
            grad_clip_norm=grad_clip_norm,
        )
        all_outputs.append(out)
        if keep_step_outputs:
            step_outputs.append(out)
    if not was_training:
        student.eval()
    mean_loss = sum(float(out.loss.item()) for out in all_outputs) / len(all_outputs)
    mean_terms = _mean_dict([out.loss_terms for out in all_outputs])
    loss_weights = all_outputs[-1].loss_weights
    mean_ema = _mean_dict([out.ema.as_dict() for out in all_outputs if out.ema is not None])
    proto = [out.diagnostics.get("teacher_prototype") for out in all_outputs if "teacher_prototype" in out.diagnostics]
    mean_diag = {"teacher_prototype": _mean_dict(proto)} if proto else {}
    return PretrainEpochOutput(
        num_steps=len(all_outputs),
        mean_loss=mean_loss,
        mean_loss_terms=mean_terms,
        loss_weights=loss_weights,
        mean_ema=mean_ema,
        mean_diagnostics=mean_diag,
        step_outputs=step_outputs,
    )
