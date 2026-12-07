"""Shared scene IO, evaluation export, and visualization for reconstruction baselines."""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

cv2 = None
rr = None
rrb = None
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEPTH_EXTS = {".exr", ".npy", ".png", ".tif", ".tiff"}
CAM_EXTS = {".txt"}


def require_cv2():
    global cv2
    if cv2 is None:
        import cv2 as cv2_mod

        cv2 = cv2_mod
    return cv2


def require_rerun():
    global rr, rrb
    if rr is None:
        import rerun as rr_mod

        rr = rr_mod
        try:
            import rerun.blueprint as rrb_mod
        except Exception:
            rrb_mod = None
        rrb = rrb_mod
    return rr, rrb


def sanitize_name(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r"[\\/:*?\"<>|\s]+", "_", name)
    return name or "scene"


def json_safe(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def save_point_cloud_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if colors.shape[0] != points.shape[0]:
        colors = np.full((points.shape[0], 3), 220, dtype=np.uint8)

    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    colors = colors[finite]

    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points, colors):
            f.write(
                f"{p[0]:.9g} {p[1]:.9g} {p[2]:.9g} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )


def collect_stem_to_path(folder: Path, exts: Iterable[str]) -> Dict[str, Path]:
    exts = {e.lower() for e in exts}
    if not folder.exists():
        return {}
    return {
        p.stem: p
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in exts
    }


def _float_tokens(line: str) -> Optional[List[float]]:
    try:
        return [float(x) for x in line.replace(",", " ").split()]
    except ValueError:
        return None


def _find_line(lines: Sequence[str], prefixes: Sequence[str]) -> int:
    prefixes = tuple(p.lower() for p in prefixes)
    for i, line in enumerate(lines):
        if line.strip().lower().startswith(prefixes):
            return i
    return -1


def _read_numeric_rows(lines: Sequence[str], start: int, n_rows: int, n_cols: int, path: Path) -> np.ndarray:
    rows: List[List[float]] = []
    for j in range(start, len(lines)):
        vals = _float_tokens(lines[j])
        if vals is None or len(vals) < n_cols:
            continue
        rows.append(vals[:n_cols])
        if len(rows) == n_rows:
            break
    if len(rows) != n_rows:
        raise ValueError(f"Cannot read {n_rows}x{n_cols} numeric matrix from {path}")
    return np.asarray(rows, dtype=np.float64)


def parse_cam_txt(cam_path: Path) -> Dict[str, object]:
    lines = [ln.strip() for ln in cam_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    idx_ext = _find_line(lines, ["extrinsic"])
    idx_int = _find_line(lines, ["intrinsic"])
    if idx_ext < 0 or idx_int < 0:
        raise ValueError(f"Invalid camera txt, missing extrinsic/intrinsic: {cam_path}")

    T_w2c = _read_numeric_rows(lines, idx_ext + 1, 4, 4, cam_path)
    K = _read_numeric_rows(lines, idx_int + 1, 3, 3, cam_path)

    height: Optional[int] = None
    width: Optional[int] = None
    fov: Optional[float] = None
    idx_hwf = -1
    for i, line in enumerate(lines):
        tokens = line.lower().replace(":", " ").split()
        if "h" in tokens and "w" in tokens and ("fov" in tokens or "hfov" in tokens):
            idx_hwf = i
            break
    if idx_hwf >= 0:
        vals = None
        for j in range(idx_hwf + 1, len(lines)):
            vals = _float_tokens(lines[j])
            if vals is not None and len(vals) >= 2:
                break
        if vals is not None and len(vals) >= 2:
            height = int(round(vals[0]))
            width = int(round(vals[1]))
            if len(vals) >= 3:
                fov = float(vals[2])

    return {
        "stem": cam_path.stem,
        "path": str(cam_path),
        "K": K,
        "T_w2c": T_w2c,
        "T_c2w": np.linalg.inv(T_w2c),
        "height": height,
        "width": width,
        "fov": fov,
    }


def read_rgb(path: Path) -> np.ndarray:
    cv2_mod = require_cv2()
    img = cv2_mod.imread(str(path), cv2_mod.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2_mod.cvtColor(img, cv2_mod.COLOR_BGR2RGB)


def read_depth(path: Path, depth_scale: float) -> np.ndarray:
    cv2_mod = require_cv2()
    suffix = path.suffix.lower()
    if suffix == ".npy":
        depth = np.load(str(path))
    elif suffix == ".exr":
        depth = cv2_mod.imread(str(path), cv2_mod.IMREAD_UNCHANGED)
        if depth is None:
            from mapanything.utils.exr import read_exr_depth

            depth = read_exr_depth(path)
    else:
        depth = cv2_mod.imread(str(path), cv2_mod.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"Cannot read depth: {path}")
    if depth.ndim == 3:
        depth = depth[..., 0]
    depth = depth.astype(np.float32)
    if float(depth_scale) != 1.0:
        depth = depth / float(depth_scale)
    return depth


def scale_K_to_depth(
    K: np.ndarray,
    cam_width: Optional[int],
    cam_height: Optional[int],
    rgb_shape: Tuple[int, int],
    depth_shape: Tuple[int, int],
) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64).copy()
    rgb_h, rgb_w = int(rgb_shape[0]), int(rgb_shape[1])
    depth_h, depth_w = int(depth_shape[0]), int(depth_shape[1])
    if cam_width is None or cam_height is None:
        cam_width, cam_height = rgb_w, rgb_h
    if int(cam_width) != depth_w or int(cam_height) != depth_h:
        sx = float(depth_w) / float(cam_width)
        sy = float(depth_h) / float(cam_height)
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
    return K


def depth_to_world_points_numpy(depth: np.ndarray, K: np.ndarray, T_c2w: np.ndarray) -> np.ndarray:
    h, w = depth.shape[:2]
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth.astype(np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (u.astype(np.float64) - cx) * z / fx
    y = (v.astype(np.float64) - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1)
    R = np.asarray(T_c2w, dtype=np.float64)[:3, :3]
    t = np.asarray(T_c2w, dtype=np.float64)[:3, 3]
    pts_world = np.einsum("ij,hwj->hwi", R, pts_cam) + t[None, None, :]
    return pts_world.astype(np.float32)


def contiguous_select(items: Sequence[str], max_count: int) -> List[str]:
    items = list(items)
    if max_count <= 0 or len(items) <= max_count:
        return items
    return items[: int(max_count)]


def select_images(args: argparse.Namespace) -> Tuple[List[str], List[Path]]:
    scene_dir = Path(args.scene_dir).expanduser().resolve()
    images_dir = scene_dir / args.images_dir
    images = collect_stem_to_path(images_dir, IMAGE_EXTS)
    if not images:
        raise RuntimeError(f"No images found under {images_dir}")

    stems = sorted(images)
    if args.frame_glob and args.frame_glob != "*":
        stems = [s for s in stems if fnmatch.fnmatch(s, args.frame_glob)]
    if args.start > 0:
        stems = stems[int(args.start) :]
    if args.stride > 1:
        stems = stems[:: int(args.stride)]
    stems = contiguous_select(stems, int(args.num_views))
    if not stems:
        raise RuntimeError(f"No frames selected under {images_dir}")
    return stems, [images[s] for s in stems]


def round_down_to_multiple(x: int, multiple: int) -> int:
    if multiple <= 1:
        return int(x)
    return max(int(multiple), int(x) // int(multiple) * int(multiple))


def target_hw(height: int, width: int, max_side: int, size_multiple: int) -> Tuple[int, int]:
    h, w = int(height), int(width)
    if max_side > 0 and max(h, w) > int(max_side):
        scale = float(max_side) / float(max(h, w))
        h = max(1, int(round(h * scale)))
        w = max(1, int(round(w * scale)))
    h = round_down_to_multiple(h, size_multiple)
    w = round_down_to_multiple(w, size_multiple)
    return h, w


def materialize_images(
    image_paths: Sequence[Path],
    stems: Sequence[str],
    out_dir: Path,
    max_side: int,
    size_multiple: int,
    copy_images: bool,
) -> Tuple[List[Path], List[Dict[str, object]]]:
    cv2_mod = require_cv2()
    marker = out_dir / ".uavff3d_reconstruction_input"
    if out_dir.exists():
        if not marker.exists():
            raise RuntimeError(
                f"Refusing to overwrite existing input folder without marker: {out_dir}. "
                "Choose a fresh --output_dir or remove it manually."
            )
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text("generated by scripts/reconstruction_export.py\n", encoding="utf-8")

    materialized: List[Path] = []
    metadata: List[Dict[str, object]] = []
    for i, (src, stem) in enumerate(zip(image_paths, stems)):
        dst = out_dir / f"{i:06d}__{sanitize_name(stem)}{src.suffix.lower()}"
        img = cv2_mod.imread(str(src), cv2_mod.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Cannot read image: {src}")
        src_h, src_w = img.shape[:2]
        dst_h, dst_w = target_hw(src_h, src_w, max_side=max_side, size_multiple=size_multiple)
        resized = (dst_h, dst_w) != (src_h, src_w)

        if resized or copy_images:
            if resized:
                img = cv2_mod.resize(img, (dst_w, dst_h), interpolation=cv2_mod.INTER_AREA)
            if not cv2_mod.imwrite(str(dst), img):
                raise RuntimeError(f"Failed to write prepared image: {dst}")
        else:
            try:
                os.symlink(src, dst)
            except OSError:
                shutil.copy2(src, dst)

        materialized.append(dst)
        metadata.append(
            {
                "index": i,
                "stem": stem,
                "source": src,
                "prepared": dst,
                "source_size": {"height": src_h, "width": src_w},
                "prepared_size": {"height": dst_h, "width": dst_w},
                "resized": resized,
            }
        )
    return materialized, metadata


def sample_points(points: np.ndarray, colors: np.ndarray, max_points: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if colors.shape[0] != points.shape[0]:
        colors = np.full((points.shape[0], 3), 220, dtype=np.uint8)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    colors = colors[finite]
    if max_points > 0 and points.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(points.shape[0], size=max_points, replace=False)
        points = points[idx]
        colors = colors[idx]
    return points, colors


def load_gt_artifacts(
    args: argparse.Namespace,
    stems: Sequence[str],
    image_paths: Sequence[Path],
) -> Tuple[List[Dict[str, object]], np.ndarray, np.ndarray, Dict[str, object]]:
    scene_dir = Path(args.scene_dir).expanduser().resolve()
    cams_dir = scene_dir / args.cams_dir
    depth_dir = scene_dir / args.depth_dir
    cam_paths = collect_stem_to_path(cams_dir, CAM_EXTS)
    depth_paths = collect_stem_to_path(depth_dir, DEPTH_EXTS)

    gt_cams: List[Dict[str, object]] = []
    point_parts: List[np.ndarray] = []
    color_parts: List[np.ndarray] = []
    num_depth_used = 0
    num_cam_used = 0
    cv2_mod = require_cv2()
    cam_cache: Dict[str, Dict[str, object]] = {}

    for stem in stems:
        cam_path = cam_paths.get(stem)
        if cam_path is None:
            continue
        try:
            cam = parse_cam_txt(cam_path)
            cam_cache[str(stem)] = cam
            T_c2w = np.asarray(cam["T_c2w"], dtype=np.float32)
            gt_cams.append({"stem": str(stem), "T_c2w": T_c2w})
            num_cam_used += 1
        except Exception as e:
            print(f"[WARN] failed to parse GT camera for {stem}: {e}")

    depth_eligible = [
        (stem, image_path)
        for stem, image_path in zip(stems, image_paths)
        if stem in cam_paths and stem in depth_paths
    ]

    if int(args.max_gt_points) > 0 and len(depth_eligible) > 0:
        per_frame_cap = max(
            1,
            int(np.ceil(float(args.max_gt_points) * 1.5 / float(len(depth_eligible)))),
        )
    else:
        per_frame_cap = 0

    print(
        f"[GT] loading sampled GT point cloud: "
        f"cameras={num_cam_used}/{len(stems)}, "
        f"depth_eligible={len(depth_eligible)}/{len(stems)}, "
        f"max_gt_points={int(args.max_gt_points)}, "
        f"per_frame_cap={int(per_frame_cap)}, "
        f"workers={max(0, int(getattr(args, 'scene_io_workers', 0)))}"
    )

    def load_one_depth(item: Tuple[int, str, Path]) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
        local_i, stem, image_path = item
        stem_str = str(stem)
        cam = cam_cache.get(stem_str)
        if cam is None:
            cam_path = cam_paths.get(stem)
            try:
                cam = parse_cam_txt(cam_path) if cam_path is not None else None
            except Exception as e:
                return local_i, None, None, f"failed to parse GT camera for {stem}: {e}"

        depth_path = depth_paths.get(stem)
        if cam is None or depth_path is None:
            return local_i, None, None, None

        try:
            rgb = read_rgb(image_path)
            depth = read_depth(depth_path, depth_scale=float(args.depth_scale))
            K = scale_K_to_depth(
                np.asarray(cam["K"], dtype=np.float64),
                cam_width=cam.get("width"),
                cam_height=cam.get("height"),
                rgb_shape=rgb.shape[:2],
                depth_shape=depth.shape[:2],
            )

            if rgb.shape[:2] != depth.shape[:2]:
                rgb = cv2_mod.resize(
                    rgb,
                    (depth.shape[1], depth.shape[0]),
                    interpolation=cv2_mod.INTER_AREA,
                )

            valid = (
                np.isfinite(depth)
                & (depth > float(args.depth_min))
                & (depth < float(args.depth_max))
            )

            if not bool(valid.any()):
                return local_i, None, None, None

            pts_world = depth_to_world_points_numpy(
                depth,
                K,
                np.asarray(cam["T_c2w"], dtype=np.float64),
            )
            valid = valid & np.isfinite(pts_world).all(axis=-1)

            if not bool(valid.any()):
                return local_i, None, None, None

            pts = pts_world[valid].reshape(-1, 3).astype(np.float32)
            cols = rgb[valid].reshape(-1, 3).astype(np.uint8)

            # Critical: sample per frame before storing.
            pts, cols = sample_points(
                pts,
                cols,
                max_points=int(per_frame_cap),
                seed=int(args.seed) + 104729 * (local_i + 1),
            )

            return local_i, pts, cols, None

        except Exception as e:
            return local_i, None, None, f"failed to load GT depth/points for {stem}: {e}"

    work_items = [
        (local_i, str(stem), image_path)
        for local_i, (stem, image_path) in enumerate(depth_eligible)
    ]
    workers = max(0, int(getattr(args, "scene_io_workers", 0)))
    if workers > 1 and len(work_items) > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            loaded_iter = executor.map(load_one_depth, work_items)
            loaded = list(loaded_iter)
    else:
        loaded = [load_one_depth(item) for item in work_items]

    for _local_i, pts, cols, warning in sorted(loaded, key=lambda item: item[0]):
        if warning:
            print(f"[WARN] {warning}")
        if pts is not None and cols is not None and pts.shape[0] > 0:
            point_parts.append(pts)
            color_parts.append(cols)
            num_depth_used += 1

    if point_parts:
        gt_points = np.concatenate(point_parts, axis=0)
        gt_colors = np.concatenate(color_parts, axis=0)
    else:
        gt_points = np.empty((0, 3), dtype=np.float32)
        gt_colors = np.empty((0, 3), dtype=np.uint8)

    gt_points, gt_colors = sample_points(
        gt_points,
        gt_colors,
        int(args.max_gt_points),
        int(args.seed) + 911,
    )

    meta = {
        "cams_dir": str(cams_dir),
        "depth_dir": str(depth_dir),
        "num_cam_matches": int(num_cam_used),
        "num_depth_pointmaps_used": int(num_depth_used),
        "max_gt_points": int(args.max_gt_points),
        "per_frame_cap": int(per_frame_cap),
    }

    print(
        f"[GT] sampled GT point cloud: "
        f"frames={num_depth_used}, points={gt_points.shape[0]:,}"
    )

    return gt_cams, gt_points, gt_colors, meta


def _camera_centers_by_stem(cams: Sequence[Dict[str, object]]) -> Dict[str, np.ndarray]:
    """Extract camera centers keyed by stem."""
    out: Dict[str, np.ndarray] = {}
    for cam in cams:
        stem = str(cam.get("stem", ""))
        if not stem:
            continue
        T = np.asarray(cam.get("T_c2w"), dtype=np.float64)
        if T.shape != (4, 4):
            continue
        center = T[:3, 3]
        if np.isfinite(center).all():
            out[stem] = center.astype(np.float64)
    return out


def _matched_pose_center_correspondences(
    gt_cams: Sequence[Dict[str, object]],
    pred_cams: Sequence[Dict[str, object]],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build matched GT/pred camera-center correspondences by stem."""
    gt_by_stem = _camera_centers_by_stem(gt_cams)
    pred_by_stem = _camera_centers_by_stem(pred_cams)

    gt_corr: List[np.ndarray] = []
    pred_corr: List[np.ndarray] = []
    matched_stems: List[str] = []

    for stem in sorted(set(gt_by_stem.keys()).intersection(pred_by_stem.keys())):
        gt_corr.append(gt_by_stem[stem])
        pred_corr.append(pred_by_stem[stem])
        matched_stems.append(stem)

    if not gt_corr:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            [],
        )

    return (
        np.asarray(gt_corr, dtype=np.float32).reshape(-1, 3),
        np.asarray(pred_corr, dtype=np.float32).reshape(-1, 3),
        matched_stems,
    )


def _estimate_similarity_umeyama(
    src: np.ndarray,
    dst: np.ndarray,
    estimate_scale: bool = True,
    eps: float = 1e-12,
) -> Tuple[float, np.ndarray, np.ndarray, bool, str]:
    """Estimate Sim3 from src to dst:  X_dst = scale * R @ X_src + t."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 3)

    if src.shape[0] < 3 or dst.shape != src.shape:
        return (
            1.0,
            np.eye(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            False,
            "not enough 3D pose correspondences to estimate pose_sim3",
        )

    finite = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    src = src[finite]
    dst = dst[finite]

    if src.shape[0] < 3:
        return (
            1.0,
            np.eye(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            False,
            "not enough finite 3D pose correspondences to estimate pose_sim3",
        )

    mu_src = np.mean(src, axis=0)
    mu_dst = np.mean(dst, axis=0)

    src_centered = src - mu_src
    dst_centered = dst - mu_dst

    src_var = float(np.mean(np.sum(src_centered * src_centered, axis=1)))
    if src_var <= eps:
        return (
            1.0,
            np.eye(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            False,
            "predicted pose centers are degenerate",
        )

    cov = (dst_centered.T @ src_centered) / float(src.shape[0])

    try:
        U, singular_values, Vt = np.linalg.svd(cov)
    except np.linalg.LinAlgError:
        return (
            1.0,
            np.eye(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            False,
            "SVD failed while estimating pose_sim3",
        )

    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1.0

    R = U @ S @ Vt

    if estimate_scale:
        scale = float(np.sum(singular_values * np.diag(S)) / src_var)
    else:
        scale = 1.0

    t = mu_dst - scale * (R @ mu_src)

    if (
        not np.isfinite(scale)
        or scale <= eps
        or not np.isfinite(R).all()
        or not np.isfinite(t).all()
    ):
        return (
            1.0,
            np.eye(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            False,
            "pose_sim3 solve produced non-finite transform",
        )

    return scale, R, t, True, "pose_sim3 estimated from matched camera centers"


def _apply_similarity_to_points(
    points: np.ndarray,
    scale: float,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        return pts

    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t, dtype=np.float64).reshape(3)

    out = (float(scale) * pts.astype(np.float64)) @ R.T
    out += t[None, :]
    return out.astype(np.float32)


def _apply_similarity_to_cameras(
    cams: Sequence[Dict[str, object]],
    scale: float,
    R: np.ndarray,
    t: np.ndarray,
) -> List[Dict[str, object]]:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t, dtype=np.float64).reshape(3)

    aligned: List[Dict[str, object]] = []
    for cam in cams:
        T = np.asarray(cam["T_c2w"], dtype=np.float64)
        T_aligned = np.eye(4, dtype=np.float32)

        # Apply pred -> GT Sim3 to camera orientation and camera center.
        T_aligned[:3, :3] = (R @ T[:3, :3]).astype(np.float32)
        T_aligned[:3, 3] = (R @ (float(scale) * T[:3, 3]) + t).astype(np.float32)

        aligned.append({**cam, "T_c2w": T_aligned})

    return aligned


def align_prediction_to_gt_pose_sim3(
    pred_points: np.ndarray,
    pred_cams: Sequence[Dict[str, object]],
    gt_cams: Sequence[Dict[str, object]],
) -> Tuple[np.ndarray, List[Dict[str, object]], Dict[str, object]]:
    """Fixed final pred->GT pose_sim3 alignment for visualization/evaluation.

    This function intentionally has no CLI mode switch. It is always pose_sim3.
    GT stays unchanged. Prediction point cloud and prediction cameras are
    transformed into the GT pose coordinate system.
    """
    gt_corr, pred_corr, matched_stems = _matched_pose_center_correspondences(
        gt_cams=gt_cams,
        pred_cams=pred_cams,
    )

    align_meta: Dict[str, object] = {
        "mode": "pose_sim3",
        "valid": False,
        "source": "pose_translations",
        "num_corr": int(gt_corr.shape[0]),
        "matched_camera_stems": matched_stems,
        "scale": 1.0,
        "R": np.eye(3, dtype=np.float32).tolist(),
        "t": np.zeros(3, dtype=np.float32).tolist(),
        "median_residual": float("nan"),
        "note": "no alignment applied",
    }

    if gt_corr.shape[0] < 3:
        align_meta["note"] = (
            f"not enough matched camera centers for pose_sim3: "
            f"{gt_corr.shape[0]} < 3; using raw prediction"
        )
        print(f"[WARN] {align_meta['note']}")
        return pred_points, list(pred_cams), align_meta

    scale, R, t, valid, note = _estimate_similarity_umeyama(
        src=pred_corr,
        dst=gt_corr,
        estimate_scale=True,
    )

    if not valid:
        align_meta["note"] = f"{note}; using raw prediction"
        print(f"[WARN] {align_meta['note']}")
        return pred_points, list(pred_cams), align_meta

    pred_points_aligned = _apply_similarity_to_points(pred_points, scale, R, t)
    pred_cams_aligned = _apply_similarity_to_cameras(pred_cams, scale, R, t)

    pred_corr_aligned = _apply_similarity_to_points(pred_corr, scale, R, t)
    residual = np.linalg.norm(
        pred_corr_aligned.astype(np.float64) - gt_corr.astype(np.float64),
        axis=1,
    )
    median_residual = float(np.median(residual)) if residual.size else float("nan")

    align_meta.update(
        {
            "valid": True,
            "num_corr": int(gt_corr.shape[0]),
            "matched_camera_stems": matched_stems,
            "scale": float(scale),
            "R": R.astype(np.float32).tolist(),
            "t": t.astype(np.float32).tolist(),
            "median_residual": median_residual,
            "note": (
                "fixed final pred->GT pose_sim3 alignment applied to predicted "
                "point cloud and predicted cameras"
            ),
        }
    )

    print(
        "Final pose_sim3 alignment: "
        f"valid=True, num_corr={align_meta['num_corr']}, "
        f"scale={align_meta['scale']:.6g}, "
        f"median_residual={median_residual:.6g}"
    )

    return pred_points_aligned, pred_cams_aligned, align_meta


def save_final_eval_outputs(
    eval_dir: Path,
    pred_cams: Sequence[Dict[str, object]],
    gt_cams: Sequence[Dict[str, object]],
    pred_points: np.ndarray,
    pred_colors: np.ndarray,
    gt_points: np.ndarray,
    gt_colors: np.ndarray,
    meta: Dict[str, object],
) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)

    stems: List[str] = []
    Ts: List[np.ndarray] = []
    valid: List[bool] = []

    for cam in pred_cams:
        stem = str(cam.get("stem", ""))
        T = np.asarray(cam.get("T_c2w"), dtype=np.float32)
        ok = T.shape == (4, 4) and np.isfinite(T).all()

        stems.append(stem)
        Ts.append(T if ok else np.full((4, 4), np.nan, dtype=np.float32))
        valid.append(bool(ok))

    np.savez_compressed(
        eval_dir / "pred_cameras.npz",
        stems=np.asarray(stems, dtype=str),
        T_c2w=np.stack(Ts, axis=0).astype(np.float32) if Ts else np.empty((0, 4, 4), dtype=np.float32),
        valid=np.asarray(valid, dtype=bool),
    )

    gt_stems: List[str] = []
    gt_Ts: List[np.ndarray] = []
    gt_valid: List[bool] = []
    for cam in gt_cams:
        stem = str(cam.get("stem", ""))
        T = np.asarray(cam.get("T_c2w"), dtype=np.float32)
        ok = T.shape == (4, 4) and np.isfinite(T).all()

        gt_stems.append(stem)
        gt_Ts.append(T if ok else np.full((4, 4), np.nan, dtype=np.float32))
        gt_valid.append(bool(ok))

    np.savez_compressed(
        eval_dir / "gt_cameras.npz",
        stems=np.asarray(gt_stems, dtype=str),
        T_c2w=np.stack(gt_Ts, axis=0).astype(np.float32)
        if gt_Ts
        else np.empty((0, 4, 4), dtype=np.float32),
        valid=np.asarray(gt_valid, dtype=bool),
    )

    points = np.asarray(pred_points, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(pred_colors, dtype=np.uint8).reshape(-1, 3)
    if colors.shape[0] != points.shape[0]:
        colors = np.full((points.shape[0], 3), 220, dtype=np.uint8)

    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    colors = colors[finite]

    save_point_cloud_ply(
        eval_dir / "pred_points.ply",
        points=points.astype(np.float32),
        colors=colors.astype(np.uint8),
    )
    save_point_cloud_ply(
        eval_dir / "gt_points.ply",
        points=gt_points,
        colors=gt_colors,
    )

    meta = dict(meta)
    meta["num_cameras"] = int(len(stems))
    meta["num_valid_cameras"] = int(np.asarray(valid, dtype=bool).sum())
    meta["num_gt_cameras"] = int(len(gt_stems))
    meta["num_valid_gt_cameras"] = int(np.asarray(gt_valid, dtype=bool).sum())
    meta["num_points"] = int(points.shape[0])
    meta["num_gt_points"] = int(
        np.asarray(gt_points, dtype=np.float32).reshape(-1, 3).shape[0]
    )
    meta["pred_points_path"] = "pred_points.ply"
    meta["gt_points_path"] = "gt_points.ply"
    meta["pred_cameras_path"] = "pred_cameras.npz"
    meta["gt_cameras_path"] = "gt_cameras.npz"

    (eval_dir / "meta.json").write_text(
        json.dumps(json_safe(meta), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved final eval outputs: {eval_dir}")


def rr_set_time(name: str, sequence: int) -> None:
    rr_mod, _ = require_rerun()
    try:
        rr_mod.set_time(name, sequence=sequence)
    except AttributeError:
        rr_mod.set_time_sequence(name, sequence)


def rr_init_save(app_id: str, recording_id: str, save_rrd: Path) -> None:
    rr_mod, _ = require_rerun()
    try:
        rr_mod.init(app_id, recording_id=recording_id, spawn=False)
    except TypeError:
        rr_mod.init(app_id, spawn=False)
    rr_mod.save(str(save_rrd))


def rr_disconnect() -> None:
    rr_mod, _ = require_rerun()
    disconnect_fn = getattr(rr_mod, "disconnect", None)
    shutdown_fn = getattr(rr_mod, "shutdown", None)
    try:
        if callable(disconnect_fn):
            disconnect_fn()
        elif callable(shutdown_fn):
            shutdown_fn()
    except Exception:
        pass


def log_view_coordinates(mode: str) -> None:
    rr_mod, _ = require_rerun()
    obj = getattr(rr_mod.ViewCoordinates, str(mode), None)
    if obj is None:
        obj = getattr(rr_mod.ViewCoordinates, "RDF")
    rr_mod.log("world", obj() if callable(obj) else obj, static=True)


def send_blueprint(background=(255, 255, 255), hide_grid: bool = False) -> None:
    rr_mod, rrb_mod = require_rerun()
    if rrb_mod is None:
        return
    try:
        line_grid = rrb_mod.LineGrid3D(visible=not hide_grid)
        blueprint = rrb_mod.Blueprint(
            rrb_mod.Spatial3DView(origin="/world", name="VGGT-SLAM", background=list(background), line_grid=line_grid),
            collapse_panels=True,
        )
        rr_mod.send_blueprint(blueprint)
    except Exception as e:
        print(f"[WARN] failed to send Rerun blueprint: {e}")


def camera_axis_strips(cams: Sequence[Dict[str, object]], axis_size: float, color_xyz: Optional[Sequence[Sequence[int]]] = None):
    strips: List[np.ndarray] = []
    colors: List[np.ndarray] = []
    if color_xyz is None:
        color_xyz = ((255, 0, 0), (0, 220, 0), (40, 80, 255))
    color_xyz_np = [np.asarray(c, dtype=np.uint8) for c in color_xyz]
    for cam in cams:
        T = np.asarray(cam["T_c2w"], dtype=np.float64)
        R = T[:3, :3]
        o = T[:3, 3]
        for axis in range(3):
            strips.append(np.stack([o, o + R[:, axis] * axis_size], axis=0).astype(np.float32))
            colors.append(color_xyz_np[axis])
    return strips, colors


def estimate_axis_size(point_arrays: Sequence[np.ndarray], cams: Sequence[Dict[str, object]], explicit: float) -> float:
    if explicit > 0:
        return float(explicit)
    valid_parts = []
    for pts in point_arrays:
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
        finite = np.isfinite(pts).all(axis=1)
        if finite.any():
            valid_parts.append(pts[finite])
    if not valid_parts and cams:
        valid_parts.append(np.asarray([np.asarray(c["T_c2w"])[:3, 3] for c in cams], dtype=np.float32))
    if not valid_parts:
        return 0.1
    pts = np.concatenate(valid_parts, axis=0)
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if not np.isfinite(diag) or diag <= 0:
        diag = 1.0
    return max(diag * 0.03, 1e-4)


def log_world_axes(points: np.ndarray, cams: Sequence[Dict[str, object]], axis_size: float, radius: float) -> None:
    rr_mod, _ = require_rerun()
    size = estimate_axis_size([points], cams, axis_size)
    origin = np.zeros(3, dtype=np.float32)
    strips = [
        np.stack([origin, origin + np.asarray([size, 0, 0], dtype=np.float32)]),
        np.stack([origin, origin + np.asarray([0, size, 0], dtype=np.float32)]),
        np.stack([origin, origin + np.asarray([0, 0, size], dtype=np.float32)]),
    ]
    kwargs = {
        "strips": strips,
        "colors": [
            np.asarray([255, 0, 0], dtype=np.uint8),
            np.asarray([0, 220, 0], dtype=np.uint8),
            np.asarray([40, 80, 255], dtype=np.uint8),
        ],
    }
    if radius > 0:
        kwargs["radii"] = float(radius)
    rr_mod.log("world/world_axes", rr_mod.LineStrips3D(**kwargs))


def write_rrd(
    args: argparse.Namespace,
    method: str,
    output_rrd: Path,
    prepared_metadata: Sequence[Dict[str, object]],
    prepared_images: Sequence[Path],
    cams: Sequence[Dict[str, object]],
    points: np.ndarray,
    colors: np.ndarray,
    gt_cams: Sequence[Dict[str, object]],
    gt_points: np.ndarray,
    gt_colors: np.ndarray,
) -> None:
    cv2_mod = require_cv2()
    rr_mod, _ = require_rerun()
    output_rrd.parent.mkdir(parents=True, exist_ok=True)
    scene_name = sanitize_name(Path(args.scene_dir).resolve().name)
    recording_id = f"{method}_{scene_name}"
    rr_init_save("uavff3d_reconstruction", recording_id, output_rrd)
    rr_set_time("frame", 0)
    log_view_coordinates(args.view_coordinates)
    send_blueprint(background=tuple(args.background), hide_grid=args.hide_grid)

    if gt_points.shape[0] > 0:
        kwargs = {"positions": gt_points.astype(np.float32), "colors": gt_colors.astype(np.uint8)}
        if args.point_radius > 0:
            kwargs["radii"] = float(args.point_radius)
        rr_mod.log("world/gt/points", rr_mod.Points3D(**kwargs))

    if points.shape[0] > 0:
        kwargs = {"positions": points.astype(np.float32), "colors": colors.astype(np.uint8)}
        if args.point_radius > 0:
            kwargs["radii"] = float(args.point_radius)
        rr_mod.log("world/pred/points", rr_mod.Points3D(**kwargs))

    axis_size = estimate_axis_size([points, gt_points], list(cams) + list(gt_cams), args.camera_axis_size)
    if gt_cams:
        gt_centers = np.asarray([np.asarray(c["T_c2w"])[:3, 3] for c in gt_cams], dtype=np.float32)
        gt_labels = [str(c["stem"]) for c in gt_cams]
        try:
            rr_mod.log("world/cameras/gt/centers", rr_mod.Points3D(positions=gt_centers, labels=gt_labels, radii=0.0))
        except TypeError:
            rr_mod.log("world/cameras/gt/centers", rr_mod.Points3D(positions=gt_centers, labels=gt_labels))
        gt_strips, gt_strip_colors = camera_axis_strips(
            gt_cams,
            axis_size=axis_size,
            color_xyz=((255, 0, 0), (0, 220, 0), (40, 80, 255)),
        )
        kwargs = {"strips": gt_strips, "colors": gt_strip_colors}
        if args.camera_axis_radius > 0:
            kwargs["radii"] = float(args.camera_axis_radius)
        rr_mod.log("world/cameras/gt/axes", rr_mod.LineStrips3D(**kwargs))
        rr_mod.log(
            "world/cameras/gt/trajectory",
            rr_mod.LineStrips3D(strips=[gt_centers], colors=[np.asarray([40, 120, 40], dtype=np.uint8)]),
        )

    if cams:
        centers = np.asarray([np.asarray(c["T_c2w"])[:3, 3] for c in cams], dtype=np.float32)
        labels = [str(c["stem"]) for c in cams]
        try:
            rr_mod.log("world/cameras/pred/centers", rr_mod.Points3D(positions=centers, labels=labels, radii=0.0))
        except TypeError:
            rr_mod.log("world/cameras/pred/centers", rr_mod.Points3D(positions=centers, labels=labels))

        strips, strip_colors = camera_axis_strips(
            cams,
            axis_size=axis_size,
            color_xyz=((255, 0, 255), (255, 180, 0), (0, 220, 255)),
        )
        kwargs = {"strips": strips, "colors": strip_colors}
        if args.camera_axis_radius > 0:
            kwargs["radii"] = float(args.camera_axis_radius)
        rr_mod.log("world/cameras/pred/axes", rr_mod.LineStrips3D(**kwargs))
        rr_mod.log(
            "world/cameras/pred/trajectory",
            rr_mod.LineStrips3D(strips=[centers], colors=[np.asarray([0, 0, 0], dtype=np.uint8)]),
        )

    if args.log_images:
        for meta, image_path in zip(prepared_metadata, prepared_images):
            img = cv2_mod.imread(str(image_path), cv2_mod.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2_mod.cvtColor(img, cv2_mod.COLOR_BGR2RGB)
            rr_mod.log(
                f"inputs/view_{int(meta['index']):06d}_{sanitize_name(str(meta['stem']))}/rgb",
                rr_mod.Image(img),
            )

    if args.show_world_axes:
        world_points = gt_points if gt_points.shape[0] > 0 else points
        log_world_axes(world_points, list(cams) + list(gt_cams), args.world_axis_size, args.world_axis_radius)

    rr_disconnect()
    print(f"Saved Rerun recording: {output_rrd}")
