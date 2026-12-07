"""EMA teacher wrapper for UAV SSL."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class EMAUpdateStats:
    momentum: float
    updated_tensors: int
    mean_abs_delta: float

    def as_dict(self) -> dict[str, float | int]:
        return {"momentum": self.momentum, "updated_tensors": self.updated_tensors, "mean_abs_delta": self.mean_abs_delta}


class EMATeacher(nn.Module):
    def __init__(self, student: nn.Module, momentum: float = 0.996) -> None:
        super().__init__()
        self.teacher = copy.deepcopy(student)
        self.momentum = momentum
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad_(False)

    def forward(self, *args, **kwargs):
        return self.teacher(*args, **kwargs)

    @torch.no_grad()
    def update(self, student: nn.Module, momentum: float | None = None) -> EMAUpdateStats:
        m = self.momentum if momentum is None else float(momentum)
        total_delta = 0.0
        count = 0
        for teacher_value, student_value in zip(self.teacher.state_dict().values(), student.state_dict().values()):
            if not torch.is_floating_point(teacher_value):
                teacher_value.copy_(student_value)
                continue
            before = teacher_value.clone()
            teacher_value.mul_(m).add_(student_value.detach(), alpha=1.0 - m)
            total_delta += float((teacher_value - before).abs().mean().item())
            count += 1
        return EMAUpdateStats(momentum=m, updated_tensors=count, mean_abs_delta=total_delta / max(count, 1))
