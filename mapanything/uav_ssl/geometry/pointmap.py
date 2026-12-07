"""Build view-wise observation records from VGGT caches."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mapanything.uav_ssl.datasets.point_record import Pointmap
from mapanything.uav_ssl.datasets.vggt_cache import VGGTCache
from mapanything.uav_ssl.geometry.projection import backproject_pixels


def estimate_depth_gradient(depth: torch.Tensor) -> torch.Tensor:
    depth_4d = depth[None, None].float()
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=depth.device,
    )[None, None]
    sobel_y = sobel_x.transpose(-1, -2)
    gx = F.conv2d(depth_4d, sobel_x, padding=1).squeeze()
    gy = F.conv2d(depth_4d, sobel_y, padding=1).squeeze()
    return torch.sqrt(gx.square() + gy.square())


def _sample_feature(feat: torch.Tensor | None, view_id: int, yy: torch.Tensor, xx: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor | None:
    if feat is None:
        return None
    fmap = feat[view_id]
    h, w = image_size
    fh, fw = fmap.shape[:2]
    if (fh, fw) == (h, w):
        return fmap[yy, xx].reshape(-1, fmap.shape[-1]).float()
    py = torch.round(yy.float() * max(fh - 1, 1) / max(h - 1, 1)).long().clamp(0, fh - 1)
    px = torch.round(xx.float() * max(fw - 1, 1) / max(w - 1, 1)).long().clamp(0, fw - 1)
    return fmap[py, px].reshape(-1, fmap.shape[-1]).float()


def build_pointmap_for_view(
    cache: VGGTCache,
    view_id: int,
    stride: int = 4,
    conf_min: float = 0.0,
    border: int = 1,
    depth_grad_max: float | None = None,
    start_obs_id: int = 0,
) -> Pointmap:
    if stride <= 0:
        raise ValueError("stride must be positive")
    h, w = cache.image_size
    device = cache.depth.device
    ys = torch.arange(0, h, stride, device=device)
    xs = torch.arange(0, w, stride, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    pixel_xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1).float()

    depth = cache.depth[view_id, yy, xx].reshape(-1).float()
    confidence = cache.depth_conf[view_id, yy, xx].reshape(-1).float()
    rgb = cache.rgb[view_id, yy, xx].reshape(-1, 3)
    rgb = rgb.float() / 255.0 if rgb.dtype == torch.uint8 else rgb.float().clamp(0.0, 1.0)
    depth_grad_map = estimate_depth_gradient(cache.depth[view_id])
    depth_grad = depth_grad_map[yy, xx].reshape(-1)
    if depth_grad_max is None or depth_grad_max <= 0:
        boundary_score = torch.ones_like(depth_grad)
    else:
        boundary_score = torch.exp(-torch.square(depth_grad / float(depth_grad_max))).clamp(0.05, 1.0)

    dense_feat = _sample_feature(cache.dense_feat, view_id, yy, xx, cache.image_size)
    patch_feat = _sample_feature(cache.patch_feat, view_id, yy, xx, cache.image_size)

    valid = (
        (depth > 0)
        & (confidence >= conf_min)
        & (pixel_xy[:, 0] >= border)
        & (pixel_xy[:, 0] <= w - 1 - border)
        & (pixel_xy[:, 1] >= border)
        & (pixel_xy[:, 1] <= h - 1 - border)
        & torch.isfinite(depth)
        & torch.isfinite(confidence)
    )
    pixel_xy = pixel_xy[valid]
    depth = depth[valid]
    confidence = confidence[valid]
    rgb = rgb[valid]
    depth_grad = depth_grad[valid]
    boundary_score = boundary_score[valid]
    if dense_feat is not None:
        dense_feat = dense_feat[valid]
    if patch_feat is not None:
        patch_feat = patch_feat[valid]

    xyz = backproject_pixels(pixel_xy, depth, cache.K[view_id], cache.T_wc[view_id])
    camera_center = cache.T_wc[view_id, :3, 3].expand_as(xyz)
    view_dir = F.normalize(xyz - camera_center, dim=-1, eps=1e-8)
    finite = torch.isfinite(xyz).all(dim=-1) & torch.isfinite(view_dir).all(dim=-1)
    n = int(finite.sum().item())
    obs_id = torch.arange(start_obs_id, start_obs_id + valid.numel(), device=device)[valid][finite]

    return Pointmap(
        obs_id=obs_id,
        view_id=torch.full((n,), view_id, device=device, dtype=torch.long),
        pixel_xy=pixel_xy[finite],
        xyz=xyz[finite],
        rgb=rgb[finite],
        depth=depth[finite],
        confidence=confidence[finite],
        view_dir=view_dir[finite],
        camera_center=camera_center[finite],
        depth_grad=depth_grad[finite],
        boundary_score=boundary_score[finite],
        dense_feat=None if dense_feat is None else dense_feat[finite],
        patch_feat=None if patch_feat is None else patch_feat[finite],
    )


def build_pointmaps_from_cache(
    cache: VGGTCache,
    stride: int = 4,
    conf_min: float = 0.0,
    border: int = 1,
    depth_grad_max: float | None = None,
) -> list[Pointmap]:
    if stride <= 0:
        raise ValueError("stride must be positive")
    pointmaps: list[Pointmap] = []
    next_obs_id = 0
    h, w = cache.image_size
    raw_samples_per_view = len(torch.arange(0, h, stride)) * len(torch.arange(0, w, stride))
    for view_id in range(cache.num_views):
        pointmap = build_pointmap_for_view(
            cache,
            view_id=view_id,
            stride=stride,
            conf_min=conf_min,
            border=border,
            depth_grad_max=depth_grad_max,
            start_obs_id=next_obs_id,
        )
        pointmaps.append(pointmap)
        next_obs_id += raw_samples_per_view
    return pointmaps
