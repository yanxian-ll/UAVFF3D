"""Frozen VGGT-Omega cache export shim."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from mapanything.models import init_model_from_config
from mapanything.uav_ssl.datasets.vggt_cache import VGGTCache
from mapanything.uav_ssl.vggt.camera_utils import (
    align_pose_scale_to_reference,
    ensure_t_wc,
)


@torch.no_grad()
def run_frozen_vggt_cache(
    input_views: list[dict[str, Any]],
    model_name: str = "vggt_omega",
    device: str = "cuda",
    machine: str = "default",
    model: torch.nn.Module | None = None,
    pose_convention: str = "T_wc",
    reference_T_wc: torch.Tensor | None = None,
) -> VGGTCache:
    """Run a MapAnything VGGT wrapper and return a normalized cache.

    The wrapper output contract is expected to contain ``depth_z`` or
    ``depth``, ``conf`` or ``depth_conf``, ``intrinsics``, ``camera_poses`` and
    ``img_no_norm``. This function intentionally keeps the model frozen.
    """
    if model is None:
        model = init_model_from_config(model_name, device=device, machine=machine)
    freeze_vggt_frontend(model)

    views_on_device = [_move_view_to_device(view, device) for view in input_views]
    outputs = model(views_on_device)
    return vggt_outputs_to_cache(
        outputs,
        model_name=model_name,
        pose_convention=pose_convention,
        reference_T_wc=reference_T_wc,
    )


def freeze_vggt_frontend(model: torch.nn.Module) -> torch.nn.Module:
    """Put a VGGT frontend in eval mode and disable gradients."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def vggt_outputs_to_cache(
    outputs: Any,
    model_name: str = "vggt_omega",
    pose_convention: str = "T_wc",
    reference_T_wc: torch.Tensor | None = None,
) -> VGGTCache:
    """Normalize supported VGGT wrapper outputs into a typed cache."""
    if pose_convention not in {"T_wc", "T_cw"}:
        raise ValueError("pose_convention must be 'T_wc' or 'T_cw'")
    if isinstance(outputs, dict) and "preds" in outputs:
        outputs = outputs["preds"]
    outputs = _as_view_outputs(outputs)

    depth_items = []
    conf_items = []
    k_items = []
    pose_items = []
    rgb_items = []
    dense_items = []
    patch_items = []
    for out in outputs:
        depth_items.append(_normalize_hw(_first_present(out, ["depth_z", "depth"]), "depth").detach().cpu())
        conf_items.append(_normalize_hw(_first_present(out, ["conf", "depth_conf"]), "depth_conf").detach().cpu())
        k_items.append(_normalize_matrix(_first_present(out, ["intrinsics", "K"]), (3, 3), "intrinsics").detach().cpu())
        pose_value = _normalize_matrix(_first_present(out, ["camera_poses", "T_wc", "T_cw"]), (4, 4), "camera_poses")
        if pose_convention == "T_cw":
            pose_value = ensure_t_wc(T_cw=pose_value)
        else:
            pose_value = ensure_t_wc(T_wc=pose_value)
        pose_items.append(pose_value.detach().cpu())
        rgb_items.append(_normalize_rgb(_first_present(out, ["img_no_norm", "rgb"])).detach().cpu())
        dense = _optional_feature(out, ["dense_feat", "dense_feature"])
        patch = _optional_feature(out, ["patch_feat", "patch_feature"])
        if dense is not None:
            dense_items.append(dense.detach().cpu())
        if patch is not None:
            patch_items.append(patch.detach().cpu())
    if dense_items and len(dense_items) != len(outputs):
        raise ValueError("dense features must be present for every view or no views")
    if patch_items and len(patch_items) != len(outputs):
        raise ValueError("patch features must be present for every view or no views")

    T_wc = torch.stack(pose_items)
    metadata: dict[str, Any] = {"model_name": model_name, "pose_convention": "T_wc"}
    if reference_T_wc is not None:
        T_wc, alignment = align_pose_scale_to_reference(T_wc, reference_T_wc.cpu())
        metadata["scale_alignment"] = alignment.as_dict()

    return VGGTCache(
        depth=torch.stack(depth_items),
        depth_conf=torch.stack(conf_items),
        K=torch.stack(k_items),
        T_wc=T_wc,
        rgb=torch.stack(rgb_items),
        dense_feat=torch.stack(dense_items) if dense_items else None,
        patch_feat=torch.stack(patch_items) if patch_items else None,
        metadata=metadata,
    )


def export_frozen_vggt_cache(
    input_views: list[dict[str, Any]],
    output_path: str | Path,
    **kwargs: Any,
) -> VGGTCache:
    cache = run_frozen_vggt_cache(input_views, **kwargs)
    cache.save(output_path)
    return cache


def _move_view_to_device(view: dict[str, Any], device: str) -> dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in view.items()
    }


def _as_view_outputs(outputs: Any) -> list[dict[str, Any]]:
    if isinstance(outputs, (list, tuple)):
        return list(outputs)
    if not isinstance(outputs, dict):
        raise TypeError("VGGT wrapper must return per-view outputs, a batched output dict, or {'preds': ...}")
    num_views = _infer_num_views(outputs)
    views: list[dict[str, Any]] = []
    for view_idx in range(num_views):
        view: dict[str, Any] = {}
        for key, value in outputs.items():
            if torch.is_tensor(value) and value.shape[0] == num_views:
                view[key] = value[view_idx]
            elif torch.is_tensor(value) and value.ndim >= 2 and value.shape[0] == 1 and value.shape[1] == num_views:
                view[key] = value[0, view_idx]
            else:
                view[key] = value
        views.append(view)
    return views


def _infer_num_views(outputs: dict[str, Any]) -> int:
    for key in ["depth_z", "depth", "conf", "depth_conf", "img_no_norm", "rgb"]:
        value = outputs.get(key)
        if not torch.is_tensor(value):
            continue
        if value.ndim >= 4 and value.shape[0] == 1:
            return int(value.shape[1])
        return int(value.shape[0])
    raise KeyError("cannot infer number of views from VGGT outputs")


def _first_present(output: dict[str, Any], keys: list[str]) -> torch.Tensor:
    for key in keys:
        value = output.get(key)
        if value is not None:
            if not torch.is_tensor(value):
                raise TypeError(f"{key} must be a tensor")
            return value
    raise KeyError(f"VGGT output needs one of: {', '.join(keys)}")


def _normalize_hw(value: torch.Tensor, name: str) -> torch.Tensor:
    value = value.float()
    while value.ndim > 2 and value.shape[0] == 1:
        value = value[0]
    if value.ndim == 3 and value.shape[-1] == 1:
        value = value[..., 0]
    if value.ndim != 2:
        raise ValueError(f"{name} must normalize to [H,W], got {tuple(value.shape)}")
    return value


def _normalize_matrix(value: torch.Tensor, shape: tuple[int, int], name: str) -> torch.Tensor:
    value = value.float()
    while value.ndim > 2 and value.shape[0] == 1:
        value = value[0]
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} must normalize to {shape}, got {tuple(value.shape)}")
    return value


def _normalize_rgb(value: torch.Tensor) -> torch.Tensor:
    while value.ndim > 3 and value.shape[0] == 1:
        value = value[0]
    if value.ndim == 3 and value.shape[0] == 3 and value.shape[-1] != 3:
        value = value.permute(1, 2, 0)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(f"rgb/img_no_norm must normalize to [H,W,3], got {tuple(value.shape)}")
    return value


def _optional_feature(output: dict[str, Any], keys: list[str]) -> torch.Tensor | None:
    value = None
    for key in keys:
        if output.get(key) is not None:
            value = output[key]
            break
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(f"{key} must be a tensor")
    while value.ndim > 3 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != 3:
        raise ValueError(f"{key} must normalize to [H,W,C], got {tuple(value.shape)}")
    return value.float()
