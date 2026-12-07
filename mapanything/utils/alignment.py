"""Pure NumPy alignment helpers shared by reconstruction benchmarks."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def estimate_scale_from_random_baselines(
    pr_corr: np.ndarray,
    gt_corr: np.ndarray,
    seed: int,
    max_pairs: int = 20000,
) -> Tuple[float, int, bool]:
    pr = np.asarray(pr_corr, dtype=np.float64).reshape(-1, 3)
    gt = np.asarray(gt_corr, dtype=np.float64).reshape(-1, 3)
    n = min(pr.shape[0], gt.shape[0])
    if n < 2:
        return 1.0, 0, False

    rng = np.random.default_rng(seed)
    if n == 2:
        i = np.asarray([0], dtype=np.int64)
        j = np.asarray([1], dtype=np.int64)
    else:
        num_pairs = min(int(max_pairs), n * (n - 1) // 2)
        i = rng.integers(0, n, size=num_pairs, endpoint=False)
        j = rng.integers(0, n, size=num_pairs, endpoint=False)
        keep = i != j
        i = i[keep]
        j = j[keep]

    if i.size == 0:
        return 1.0, 0, False

    d_pr = np.linalg.norm(pr[i] - pr[j], axis=1)
    d_gt = np.linalg.norm(gt[i] - gt[j], axis=1)
    valid = (
        np.isfinite(d_pr)
        & np.isfinite(d_gt)
        & (d_pr > 1e-8)
        & (d_gt > 0)
    )
    if not valid.any():
        return 1.0, 0, False

    ratios = d_gt[valid] / d_pr[valid]
    ratios = ratios[np.isfinite(ratios) & (ratios > 1e-12)]
    if ratios.size == 0:
        return 1.0, 0, False
    return float(np.median(ratios)), int(ratios.size), True


def yaw_rotation_from_xy_correspondences(
    src_xy: np.ndarray, dst_xy: np.ndarray
) -> Tuple[float, bool, str]:
    src = np.asarray(src_xy, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_xy, dtype=np.float64).reshape(-1, 2)
    if src.shape[0] < 2 or dst.shape[0] != src.shape[0]:
        return 0.0, False, "not enough correspondences to estimate yaw"

    src_centered = src - np.mean(src, axis=0, keepdims=True)
    dst_centered = dst - np.mean(dst, axis=0, keepdims=True)
    if (
        np.linalg.norm(src_centered) < 1e-8
        or np.linalg.norm(dst_centered) < 1e-8
    ):
        return (
            0.0,
            False,
            "not enough non-zero XY baselines to estimate yaw",
        )

    cross = float(
        np.sum(
            src_centered[:, 0] * dst_centered[:, 1]
            - src_centered[:, 1] * dst_centered[:, 0]
        )
    )
    dot = float(
        np.sum(
            src_centered[:, 0] * dst_centered[:, 0]
            + src_centered[:, 1] * dst_centered[:, 1]
        )
    )
    yaw = float(np.arctan2(cross, dot))
    if not np.isfinite(yaw):
        return 0.0, False, "yaw solve produced non-finite angle"
    return yaw, True, "yaw estimated from XY pose baselines"


def rotation_matrix_z(yaw: float) -> np.ndarray:
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    return np.asarray(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def estimate_scale_yaw_translation_from_correspondences(
    src: np.ndarray,
    dst: np.ndarray,
    seed: int,
) -> Tuple[float, np.ndarray, np.ndarray, bool, Dict[str, object]]:
    """Estimate the spatial-pipeline scale + Z-yaw + translation transform."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    finite = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    src = src[finite]
    dst = dst[finite]
    if src.shape[0] == 0:
        return 1.0, np.eye(3), np.zeros(3), False, {
            "num_corr": int(src.shape[0]),
            "num_scale_pairs": 0,
            "yaw_degrees": 0.0,
            "yaw_valid": False,
            "note": "not enough correspondences",
        }
    if src.shape[0] == 1:
        # With one correspondence, scale and yaw are unobservable, but a 3D
        # translation is still fully determined.
        t = dst[0] - src[0]
        valid = bool(np.isfinite(t).all())
        return 1.0, np.eye(3, dtype=np.float64), t, valid, {
            "num_corr": 1,
            "num_scale_pairs": 0,
            "yaw_degrees": 0.0,
            "yaw_valid": False,
            "note": "single correspondence: translation-only fallback",
        }

    scale, num_scale_pairs, scale_valid = estimate_scale_from_random_baselines(
        pr_corr=src, gt_corr=dst, seed=seed
    )
    if not scale_valid:
        # Preserve the spatial pipeline's established fallback: yaw and
        # translation are still estimated with unit scale.
        scale = 1.0

    scaled_src = float(scale) * src
    yaw, yaw_valid, yaw_note = yaw_rotation_from_xy_correspondences(
        src_xy=scaled_src[:, :2], dst_xy=dst[:, :2]
    )
    R = rotation_matrix_z(yaw)
    transformed = scaled_src @ R.T
    t = np.median(dst - transformed, axis=0)
    valid = bool(
        np.isfinite(scale)
        and scale > 1e-12
        and np.isfinite(R).all()
        and np.isfinite(t).all()
    )
    return float(scale), R, t, valid, {
        "num_corr": int(src.shape[0]),
        "num_scale_pairs": int(num_scale_pairs),
        "yaw_degrees": float(np.degrees(yaw)),
        "yaw_valid": bool(yaw_valid),
        "note": (
            yaw_note if scale_valid else f"scale fallback to 1.0; {yaw_note}"
        ),
    }
