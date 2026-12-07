"""One optimization step for UAV SSL pretraining."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from mapanything.uav_ssl.models.ema import EMATeacher, EMAUpdateStats
from mapanything.uav_ssl.models.ptv3_input import PTInput
from mapanything.uav_ssl.ssl.pretrain_objective import (
    compute_pretrain_losses,
    PretrainBatch,
    PretrainLossConfig,
)
from mapanything.uav_ssl.ssl.sonata_loss import prototype_assignment_stats


@dataclass
class PretrainStepOutput:
    loss: torch.Tensor
    loss_terms: dict[str, float]
    loss_weights: dict[str, float]
    ema: EMAUpdateStats | None = None
    diagnostics: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "loss": float(self.loss.detach().item()),
            "loss_terms": self.loss_terms,
            "loss_weights": self.loss_weights,
            "ema": None if self.ema is None else self.ema.as_dict(),
            "diagnostics": self.diagnostics,
        }


def uav_ssl_pretrain_step(
    student,
    teacher: EMATeacher,
    batch: PretrainBatch,
    optimizer: torch.optim.Optimizer,
    loss_config: PretrainLossConfig,
    ema_momentum: float | None = None,
    grad_clip_norm: float | None = None,
    zero_grad: bool = True,
) -> PretrainStepOutput:
    if zero_grad:
        optimizer.zero_grad(set_to_none=True)
    canonical_student = student(batch.canonical_input)
    frame_student = student(batch.frame_input, return_feature=False, return_position=False)
    noisy_canonical_student = None
    if loss_config.lam3c_noise_weight > 0:
        noisy_canonical_student = student(
            _make_noisy_canonical_input(batch.canonical_input, jitter_std=loss_config.lam3c_noise_jitter_std),
            return_feature=False,
            return_position=False,
        )
    with torch.no_grad():
        canonical_teacher = teacher(batch.canonical_input, return_feature=False, return_position=False)
    output = compute_pretrain_losses(
        batch,
        frame_logits=frame_student.prototype_logits,
        canonical_teacher_probs=torch.softmax(canonical_teacher.prototype_logits, dim=-1) if canonical_teacher.prototype_logits is not None else None,
        canonical_student_logits=canonical_student.prototype_logits,
        canonical_teacher_logits=canonical_teacher.prototype_logits,
        frame_embeddings=frame_student.embedding,
        canonical_embeddings=canonical_student.embedding,
        noisy_canonical_embeddings=None if noisy_canonical_student is None else noisy_canonical_student.embedding,
        canonical_feature_pred=canonical_student.feature_pred,
        canonical_position_pred=canonical_student.position_pred,
        config=loss_config,
    )
    output.total.backward()
    if grad_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip_norm)
    optimizer.step()
    ema_stats = teacher.update(student, momentum=ema_momentum)
    diagnostics = {}
    if canonical_teacher.prototype_logits is not None:
        diagnostics["teacher_prototype"] = prototype_assignment_stats(canonical_teacher.prototype_logits).as_dict()
    return PretrainStepOutput(
        loss=output.total.detach(),
        loss_terms=output.detached_terms(),
        loss_weights=output.weights,
        ema=ema_stats,
        diagnostics=diagnostics,
    )


def _make_noisy_canonical_input(inputs: PTInput, jitter_std: float = 0.01) -> PTInput:
    return PTInput(
        coord=inputs.coord + torch.randn_like(inputs.coord) * float(jitter_std),
        feat=inputs.feat,
        offset=inputs.offset,
        metadata={**dict(inputs.metadata), "input_type": "canonical_cloud_noisy"},
    )
