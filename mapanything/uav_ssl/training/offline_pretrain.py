"""Offline UAV SSL pretraining over saved geometry samples."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch

from mapanything.uav_ssl.configs import get_pretrain_preset, PretrainExperimentPreset
from mapanything.uav_ssl.datasets.pretrain_sample import load_pretrain_sample
from mapanything.uav_ssl.models.ema import EMATeacher
from mapanything.uav_ssl.models.ptv3_input import PTInput
from mapanything.uav_ssl.models.ptv3_wrapper import UAVSSLPTv3Wrapper
from mapanything.uav_ssl.ssl.feature_target import CanonicalFeatureTarget
from mapanything.uav_ssl.ssl.pretrain_loop import (
    PretrainEpochOutput,
    run_uav_ssl_pretrain_epoch,
)
from mapanything.uav_ssl.ssl.pretrain_objective import (
    build_pretrain_batch,
    PretrainBatch,
)
from mapanything.uav_ssl.ssl.pretrain_step import uav_ssl_pretrain_step
from mapanything.uav_ssl.ssl.simc3d_targets import CanonicalPositionTarget
from mapanything.uav_ssl.training.checkpoint import (
    load_uav_ssl_checkpoint,
    save_uav_ssl_checkpoint,
)


@dataclass
class OfflinePretrainConfig:
    sample_paths: list[str | Path]
    preset_name: str = "e3"
    epochs: int = 1
    lr: float = 1e-3
    embed_dim: int = 128
    ema_momentum: float = 0.996
    checkpoint_path: str | Path | None = None

    def __post_init__(self) -> None:
        if not self.sample_paths:
            raise ValueError("sample_paths must be non-empty")


@dataclass
class OfflinePretrainResult:
    preset: PretrainExperimentPreset
    student: UAVSSLPTv3Wrapper
    teacher: EMATeacher
    epoch_outputs: list[PretrainEpochOutput] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "preset": self.preset.name,
            "epochs": len(self.epoch_outputs),
            "epoch_outputs": [epoch.as_dict() for epoch in self.epoch_outputs],
        }


@dataclass
class StreamingOfflinePretrainConfig:
    sample_sources: list[str | Path]
    preset_name: str = "e3"
    output_dir: str | Path = "outputs/uav_ssl_pretrain"
    epochs: int = 1
    lr: float = 1e-3
    embed_dim: int = 128
    ema_momentum: float = 0.996
    device: str = "auto"
    seed: int = 0
    shuffle: bool = True
    max_samples_per_epoch: int | None = None
    grad_clip_norm: float | None = None
    checkpoint_every: int = 1
    resume_checkpoint: str | Path | None = None
    keep_epoch_checkpoints: bool = True

    def __post_init__(self) -> None:
        if not self.sample_sources:
            raise ValueError("sample_sources must be non-empty")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be positive")


@dataclass
class StreamingOfflinePretrainResult:
    preset: PretrainExperimentPreset
    sample_paths: list[Path]
    output_dir: Path
    student: UAVSSLPTv3Wrapper
    teacher: EMATeacher
    epoch_outputs: list[PretrainEpochOutput] = field(default_factory=list)
    checkpoint_paths: list[Path] = field(default_factory=list)
    report_path: Path | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "preset": self.preset.name,
            "num_samples": len(self.sample_paths),
            "output_dir": str(self.output_dir),
            "epochs": len(self.epoch_outputs),
            "checkpoint_paths": [str(path) for path in self.checkpoint_paths],
            "report_path": None if self.report_path is None else str(self.report_path),
            "epoch_outputs": [epoch.as_dict() for epoch in self.epoch_outputs],
        }


def discover_pretrain_sample_paths(sources: list[str | Path]) -> list[Path]:
    """Resolve .pt/.pth samples from files, directories, or text/json manifests."""
    paths: list[Path] = []
    for source in sources:
        path = Path(source)
        if path.is_dir():
            paths.extend(sorted(item for item in path.rglob("*") if item.suffix.lower() in {".pt", ".pth"}))
            continue
        if not path.exists():
            raise FileNotFoundError(path)
        suffix = path.suffix.lower()
        if suffix in {".pt", ".pth"}:
            paths.append(path)
        elif suffix in {".txt", ".lst"}:
            paths.extend(_read_text_manifest(path))
        elif suffix == ".json":
            paths.extend(_read_json_manifest(path))
        else:
            raise ValueError(f"unsupported sample source '{path}'")
    unique = []
    seen = set()
    for path in paths:
        resolved = path.expanduser()
        key = str(resolved)
        if key not in seen:
            unique.append(resolved)
            seen.add(key)
    if not unique:
        raise ValueError("no pretrain samples found")
    return unique


def _read_text_manifest(path: Path) -> list[Path]:
    base = path.parent
    items = []
    for line in path.read_text().splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        item = Path(value)
        items.append(item if item.is_absolute() else base / item)
    return items


def _read_json_manifest(path: Path) -> list[Path]:
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        payload = payload.get("samples", payload.get("sample_paths"))
    if not isinstance(payload, list):
        raise ValueError("json manifest must be a list or contain 'samples'")
    base = path.parent
    items = []
    for entry in payload:
        value = entry.get("path") if isinstance(entry, dict) else entry
        if not isinstance(value, str):
            raise ValueError("json manifest entries must be paths or {'path': ...}")
        item = Path(value)
        items.append(item if item.is_absolute() else base / item)
    return items


def build_batches_from_sample_paths(paths: list[str | Path], preset: PretrainExperimentPreset) -> list[PretrainBatch]:
    batches = []
    for path in paths:
        sample = load_pretrain_sample(path)
        batches.append(
            build_pretrain_batch(
                sample,
                include_normal=preset.batch.include_normal,
                feature_kind=preset.batch.feature_kind,
                feature_tracked_only=preset.batch.feature_tracked_only,
                position_target=preset.batch.position_target,
                position_image_size=preset.batch.position_image_size,
                position_tracked_only=preset.batch.position_tracked_only,
                metadata={"preset": preset.name, "sample_path": str(path)},
            )
        )
    return batches


def infer_head_dims_from_batch(
    preset: PretrainExperimentPreset,
    batch: PretrainBatch,
) -> tuple[int | None, int | None, int | None]:
    prototype_dim = preset.heads.prototype_dim
    feature_dim = preset.heads.feature_dim
    position_dim = preset.heads.position_dim
    if feature_dim is None and preset.loss.feature_weight > 0:
        if batch.canonical_feature_target is None:
            raise ValueError("preset requires feature loss but batch has no feature target")
        feature_dim = int(batch.canonical_feature_target.target.shape[-1])
        if feature_dim <= 0:
            raise ValueError("feature target is empty; VGGT cache must contain requested features")
    if position_dim is None and preset.loss.position_weight > 0:
        if batch.canonical_position_target is None:
            raise ValueError("preset requires position loss but batch has no position target")
        position_dim = int(batch.canonical_position_target.target.shape[-1])
    return prototype_dim, feature_dim, position_dim


def build_student_from_preset(
    preset: PretrainExperimentPreset,
    embed_dim: int = 128,
    input_feat_dim: int = 3,
    prototype_dim: int | None = None,
    feature_dim: int | None = None,
    position_dim: int | None = None,
) -> UAVSSLPTv3Wrapper:
    return UAVSSLPTv3Wrapper(
        input_feat_dim=input_feat_dim,
        embed_dim=embed_dim,
        prototype_dim=preset.heads.prototype_dim if prototype_dim is None else prototype_dim,
        feature_dim=preset.heads.feature_dim if feature_dim is None else feature_dim,
        position_dim=preset.heads.position_dim if position_dim is None else position_dim,
    )


def build_pretrain_batch_from_path(path: str | Path, preset: PretrainExperimentPreset) -> PretrainBatch:
    sample = load_pretrain_sample(path)
    return build_pretrain_batch(
        sample,
        include_normal=preset.batch.include_normal,
        feature_kind=preset.batch.feature_kind,
        feature_tracked_only=preset.batch.feature_tracked_only,
        position_target=preset.batch.position_target,
        position_image_size=preset.batch.position_image_size,
        position_tracked_only=preset.batch.position_tracked_only,
        metadata={"preset": preset.name, "sample_path": str(path)},
    )


def move_pretrain_batch_to_device(batch: PretrainBatch, device: torch.device | str) -> PretrainBatch:
    device = torch.device(device)
    return PretrainBatch(
        canonical_input=_move_pt_input(batch.canonical_input, device),
        frame_input=_move_pt_input(batch.frame_input, device),
        obs_to_canonical=batch.obs_to_canonical.to(device),
        association_weight=batch.association_weight.to(device),
        merged_obs_ids=batch.merged_obs_ids.to(device),
        sample=batch.sample,
        canonical_feature_target=_move_feature_target(batch.canonical_feature_target, device),
        canonical_position_target=_move_position_target(batch.canonical_position_target, device),
        diagnostics=dict(batch.diagnostics),
    )


def _move_pt_input(value: PTInput, device: torch.device) -> PTInput:
    return PTInput(
        coord=value.coord.to(device),
        feat=value.feat.to(device),
        offset=value.offset.to(device),
        metadata=_move_metadata(value.metadata, device),
    )


def _move_feature_target(target: CanonicalFeatureTarget | None, device: torch.device) -> CanonicalFeatureTarget | None:
    if target is None:
        return None
    return CanonicalFeatureTarget(
        target=target.target.to(device),
        valid=target.valid.to(device),
        weight=target.weight.to(device),
        feature_kind=target.feature_kind,
    )


def _move_position_target(target: CanonicalPositionTarget | None, device: torch.device) -> CanonicalPositionTarget | None:
    if target is None:
        return None
    return CanonicalPositionTarget(
        target=target.target.to(device),
        valid=target.valid.to(device),
        weight=target.weight.to(device),
        image_size=target.image_size,
    )


def _move_metadata(metadata: dict[str, object], device: torch.device) -> dict[str, object]:
    moved: dict[str, object] = {}
    for key, value in metadata.items():
        moved[key] = _move_metadata_value(value, device)
    return moved


def _move_metadata_value(value: object, device: torch.device) -> object:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return _move_metadata(value, device)
    if isinstance(value, list):
        return [_move_metadata_value(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_metadata_value(item, device) for item in value)
    return value


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _load_first_batch(paths: list[Path], preset: PretrainExperimentPreset) -> PretrainBatch:
    if not paths:
        raise ValueError("at least one sample path is required")
    return build_pretrain_batch_from_path(paths[0], preset)


def _sample_epoch_paths(paths: list[Path], cfg: StreamingOfflinePretrainConfig, epoch: int) -> list[Path]:
    epoch_paths = list(paths)
    if cfg.shuffle:
        rng = random.Random(int(cfg.seed) + int(epoch))
        rng.shuffle(epoch_paths)
    if cfg.max_samples_per_epoch is not None:
        epoch_paths = epoch_paths[: int(cfg.max_samples_per_epoch)]
    return epoch_paths


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def _epoch_report(output: PretrainEpochOutput, epoch: int, sample_paths: list[Path]) -> dict[str, object]:
    report = output.as_dict()
    report["epoch"] = epoch
    report["sample_paths"] = [str(path) for path in sample_paths]
    return report


def run_offline_pretrain_from_paths(config: OfflinePretrainConfig) -> OfflinePretrainResult:
    preset = get_pretrain_preset(config.preset_name)
    batches = build_batches_from_sample_paths(list(config.sample_paths), preset)
    input_feat_dim = batches[0].canonical_input.feat.shape[-1]
    prototype_dim, feature_dim, position_dim = infer_head_dims_from_batch(preset, batches[0])
    student = build_student_from_preset(
        preset,
        embed_dim=config.embed_dim,
        input_feat_dim=input_feat_dim,
        prototype_dim=prototype_dim,
        feature_dim=feature_dim,
        position_dim=position_dim,
    )
    teacher = EMATeacher(student, momentum=config.ema_momentum)
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.lr)
    epoch_outputs = []
    for _ in range(config.epochs):
        epoch_outputs.append(
            run_uav_ssl_pretrain_epoch(
                student=student,
                teacher=teacher,
                batches=batches,
                optimizer=optimizer,
                loss_config=preset.loss,
                ema_momentum=config.ema_momentum,
            )
        )
    if config.checkpoint_path is not None:
        save_uav_ssl_checkpoint(
            config.checkpoint_path,
            student=student,
            teacher=teacher,
            optimizer=optimizer,
            metadata={"preset": preset.name},
            epoch_reports=[epoch.as_dict() for epoch in epoch_outputs],
        )
    return OfflinePretrainResult(preset=preset, student=student, teacher=teacher, epoch_outputs=epoch_outputs)


def run_streaming_offline_pretrain(config: StreamingOfflinePretrainConfig) -> StreamingOfflinePretrainResult:
    """Run full offline training from sample paths without loading all samples at once."""
    torch.manual_seed(int(config.seed))
    random.seed(int(config.seed))

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_paths = discover_pretrain_sample_paths(list(config.sample_sources))
    preset = get_pretrain_preset(config.preset_name)
    first_batch = _load_first_batch(sample_paths, preset)
    input_feat_dim = int(first_batch.canonical_input.feat.shape[-1])
    prototype_dim, feature_dim, position_dim = infer_head_dims_from_batch(preset, first_batch)
    student = build_student_from_preset(
        preset,
        embed_dim=config.embed_dim,
        input_feat_dim=input_feat_dim,
        prototype_dim=prototype_dim,
        feature_dim=feature_dim,
        position_dim=position_dim,
    )
    teacher = EMATeacher(student, momentum=config.ema_momentum)
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.lr)
    device = _resolve_device(config.device)
    student.to(device)
    teacher.to(device)

    prior_epoch_reports: list[dict[str, object]] = []
    if config.resume_checkpoint is not None:
        loaded = load_uav_ssl_checkpoint(
            config.resume_checkpoint,
            student=student,
            teacher=teacher,
            optimizer=optimizer,
        )
        prior_epoch_reports = loaded.epoch_reports

    epoch_outputs: list[PretrainEpochOutput] = []
    checkpoint_paths: list[Path] = []
    all_epoch_reports = list(prior_epoch_reports)

    for epoch in range(1, int(config.epochs) + 1):
        epoch_paths = _sample_epoch_paths(sample_paths, config, epoch)
        if not epoch_paths:
            raise ValueError("epoch has no samples after max_samples_per_epoch filtering")
        step_outputs = []
        was_training = student.training
        student.train()
        for sample_path in epoch_paths:
            batch = build_pretrain_batch_from_path(sample_path, preset)
            batch = move_pretrain_batch_to_device(batch, device)
            step_outputs.append(
                uav_ssl_pretrain_step(
                    student=student,
                    teacher=teacher,
                    batch=batch,
                    optimizer=optimizer,
                    loss_config=preset.loss,
                    ema_momentum=config.ema_momentum,
                    grad_clip_norm=config.grad_clip_norm,
                )
            )
        if not was_training:
            student.eval()
        epoch_output = _summarize_step_outputs(step_outputs)
        epoch_outputs.append(epoch_output)
        epoch_report = _epoch_report(epoch_output, epoch=epoch, sample_paths=epoch_paths)
        all_epoch_reports.append(epoch_report)

        if epoch % int(config.checkpoint_every) == 0:
            checkpoint_path = output_dir / f"epoch_{epoch:04d}.pt"
            save_uav_ssl_checkpoint(
                checkpoint_path,
                student=student,
                teacher=teacher,
                optimizer=optimizer,
                metadata={
                    "preset": preset.name,
                    "epoch": epoch,
                    "sample_sources": [str(item) for item in config.sample_sources],
                    "input_feat_dim": input_feat_dim,
                    "prototype_dim": prototype_dim,
                    "feature_dim": feature_dim,
                    "position_dim": position_dim,
                },
                epoch_reports=all_epoch_reports,
            )
            checkpoint_paths.append(checkpoint_path)
            if not config.keep_epoch_checkpoints:
                for old_path in checkpoint_paths[:-1]:
                    old_path.unlink(missing_ok=True)
                checkpoint_paths = checkpoint_paths[-1:]

        latest_path = output_dir / "latest.pt"
        save_uav_ssl_checkpoint(
            latest_path,
            student=student,
            teacher=teacher,
            optimizer=optimizer,
            metadata={
                "preset": preset.name,
                "epoch": epoch,
                "sample_sources": [str(item) for item in config.sample_sources],
                "input_feat_dim": input_feat_dim,
                "prototype_dim": prototype_dim,
                "feature_dim": feature_dim,
                "position_dim": position_dim,
            },
            epoch_reports=all_epoch_reports,
        )
        if latest_path not in checkpoint_paths:
            checkpoint_paths.append(latest_path)

    report_path = output_dir / "training_report.json"
    result = StreamingOfflinePretrainResult(
        preset=preset,
        sample_paths=sample_paths,
        output_dir=output_dir,
        student=student,
        teacher=teacher,
        epoch_outputs=epoch_outputs,
        checkpoint_paths=checkpoint_paths,
        report_path=report_path,
    )
    _write_json(report_path, result.as_dict())
    return result


def _mean_dict(dicts: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for item in dicts for key in item})
    return {key: sum(float(item.get(key, 0.0)) for item in dicts) / max(len(dicts), 1) for key in keys}


def _summarize_step_outputs(step_outputs) -> PretrainEpochOutput:
    if not step_outputs:
        raise ValueError("cannot summarize an empty epoch")
    mean_loss = sum(float(out.loss.item()) for out in step_outputs) / len(step_outputs)
    mean_terms = _mean_dict([out.loss_terms for out in step_outputs])
    loss_weights = step_outputs[-1].loss_weights
    mean_ema = _mean_dict([out.ema.as_dict() for out in step_outputs if out.ema is not None])
    proto = [out.diagnostics.get("teacher_prototype") for out in step_outputs if "teacher_prototype" in out.diagnostics]
    mean_diag = {"teacher_prototype": _mean_dict(proto)} if proto else {}
    return PretrainEpochOutput(
        num_steps=len(step_outputs),
        mean_loss=mean_loss,
        mean_loss_terms=mean_terms,
        loss_weights=loss_weights,
        mean_ema=mean_ema,
        mean_diagnostics=mean_diag,
        step_outputs=[],
    )
