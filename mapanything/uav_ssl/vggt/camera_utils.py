"""Camera utilities for frozen VGGT-Omega cache export."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PoseScaleAlignment:
    """Similarity-scale result for aligning predicted camera centers."""

    scale: torch.Tensor
    pred_center: torch.Tensor
    target_center: torch.Tensor
    num_pairs: int

    def as_dict(self) -> dict[str, torch.Tensor | int]:
        return {
            "scale": self.scale,
            "pred_center": self.pred_center,
            "target_center": self.target_center,
            "num_pairs": self.num_pairs,
        }


def ensure_t_wc(T_wc: torch.Tensor | None = None, T_cw: torch.Tensor | None = None) -> torch.Tensor:
    """Return camera-to-world poses from exactly one supported convention."""
    if (T_wc is None) == (T_cw is None):
        raise ValueError("provide exactly one of T_wc or T_cw")
    pose = T_wc if T_wc is not None else torch.linalg.inv(T_cw)
    if pose is None:
        raise ValueError("pose cannot be None")
    pose = pose.float()
    if pose.shape[-2:] != (4, 4):
        raise ValueError(f"pose must end with [4,4], got {tuple(pose.shape)}")
    if not torch.isfinite(pose).all():
        raise ValueError("pose contains NaN or Inf")
    return pose


def camera_centers(T_wc: torch.Tensor) -> torch.Tensor:
    T_wc = ensure_t_wc(T_wc=T_wc)
    return T_wc[..., :3, 3]


def invert_poses(T_wc: torch.Tensor) -> torch.Tensor:
    return torch.linalg.inv(ensure_t_wc(T_wc=T_wc))


def normalize_intrinsics_for_resize(
    K: torch.Tensor,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> torch.Tensor:
    """Scale pixel intrinsics from ``src_size`` to ``dst_size``.

    Sizes are ``(height, width)``. This keeps the route's depth/cache tensors in
    original image coordinates even when a frontend runs at another resolution.
    """
    src_h, src_w = src_size
    dst_h, dst_w = dst_size
    if src_h <= 0 or src_w <= 0 or dst_h <= 0 or dst_w <= 0:
        raise ValueError("image sizes must be positive")
    out = K.float().clone()
    out[..., 0, :] *= float(dst_w) / float(src_w)
    out[..., 1, :] *= float(dst_h) / float(src_h)
    return out


def align_pose_scale_to_reference(
    pred_T_wc: torch.Tensor,
    ref_T_wc: torch.Tensor,
    valid: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, PoseScaleAlignment]:
    """Align predicted camera translation scale to reference camera centers.

    Rotation is preserved. Translation is centered, scaled by a robust median
    pairwise-distance ratio, then shifted to the reference center. This is the
    intended first-pass GPS/pose scale correction from the technical route.
    """
    pred_T_wc = ensure_t_wc(T_wc=pred_T_wc)
    ref_T_wc = ensure_t_wc(T_wc=ref_T_wc).to(device=pred_T_wc.device, dtype=pred_T_wc.dtype)
    if pred_T_wc.shape != ref_T_wc.shape:
        raise ValueError("pred_T_wc and ref_T_wc must have the same shape")
    pred_centers = camera_centers(pred_T_wc)
    ref_centers = camera_centers(ref_T_wc)
    if valid is None:
        valid_mask = torch.isfinite(pred_centers).all(dim=-1) & torch.isfinite(ref_centers).all(dim=-1)
    else:
        valid_mask = valid.to(device=pred_T_wc.device, dtype=torch.bool)
    if int(valid_mask.sum().item()) < 2:
        scale = pred_T_wc.new_ones(())
        pred_center = pred_centers[valid_mask].mean(dim=0) if torch.any(valid_mask) else pred_centers.mean(dim=0)
        ref_center = ref_centers[valid_mask].mean(dim=0) if torch.any(valid_mask) else ref_centers.mean(dim=0)
    else:
        pred_valid = pred_centers[valid_mask]
        ref_valid = ref_centers[valid_mask]
        pred_d = torch.pdist(pred_valid)
        ref_d = torch.pdist(ref_valid)
        pair_valid = pred_d > eps
        if torch.any(pair_valid):
            scale = torch.median(ref_d[pair_valid] / pred_d[pair_valid].clamp_min(eps))
        else:
            scale = pred_T_wc.new_ones(())
        pred_center = pred_valid.mean(dim=0)
        ref_center = ref_valid.mean(dim=0)

    aligned = pred_T_wc.clone()
    aligned[..., :3, 3] = (pred_centers - pred_center) * scale + ref_center
    return aligned, PoseScaleAlignment(
        scale=scale,
        pred_center=pred_center,
        target_center=ref_center,
        num_pairs=int(valid_mask.sum().item()),
    )
