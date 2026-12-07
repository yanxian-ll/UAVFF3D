"""Configuration presets for UAV SSL experiments."""

from mapanything.uav_ssl.configs.pretrain_presets import (
    available_pretrain_presets,
    BatchTargetConfig,
    get_pretrain_preset,
    ModelHeadConfig,
    PretrainExperimentPreset,
)

__all__ = [
    "BatchTargetConfig",
    "ModelHeadConfig",
    "PretrainExperimentPreset",
    "available_pretrain_presets",
    "get_pretrain_preset",
]
