"""Projection helpers with one explicit pose convention.

All public functions accept ``T_wc`` camera-to-world poses. When world points
need to be projected into a view, this module computes ``T_cw`` internally.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def homogenize(points: torch.Tensor) -> torch.Tensor:
    return torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)


def transform_points(points: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    original_shape = points.shape
    points_flat = points.reshape(-1, 3)
    points_h = homogenize(points_flat)
    transformed = points_h @ transform.transpose(-1, -2)
    return transformed[..., :3].reshape(original_shape)


def backproject_pixels(
    pixel_xy: torch.Tensor,
    depth: torch.Tensor,
    K: torch.Tensor,
    T_wc: torch.Tensor,
) -> torch.Tensor:
    """Backproject pixels with z-depth into world coordinates."""
    x = pixel_xy[..., 0]
    y = pixel_xy[..., 1]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    z = depth
    xyz_cam = torch.stack(
        [(x - cx) * z / fx, (y - cy) * z / fy, z],
        dim=-1,
    )
    return transform_points(xyz_cam, T_wc)


def project_camera(points_cam: torch.Tensor, K: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    z = points_cam[..., 2].clamp(min=1e-8)
    u = K[0, 0] * points_cam[..., 0] / z + K[0, 2]
    v = K[1, 1] * points_cam[..., 1] / z + K[1, 2]
    return torch.stack([u, v], dim=-1), points_cam[..., 2]


def world_to_camera(points_world: torch.Tensor, T_wc: torch.Tensor) -> torch.Tensor:
    return transform_points(points_world, torch.linalg.inv(T_wc))


def project_world_to_view(
    points_world: torch.Tensor,
    K: torch.Tensor,
    T_wc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    points_cam = world_to_camera(points_world, T_wc)
    return project_camera(points_cam, K)


def pixels_inside(pixel_xy: torch.Tensor, height: int, width: int, border: float = 0.0) -> torch.Tensor:
    return (
        (pixel_xy[..., 0] >= border)
        & (pixel_xy[..., 0] <= (width - 1 - border))
        & (pixel_xy[..., 1] >= border)
        & (pixel_xy[..., 1] <= (height - 1 - border))
    )


def bilinear_sample_map(image: torch.Tensor, pixel_xy: torch.Tensor) -> torch.Tensor:
    """Sample an ``[H,W]`` or ``[H,W,C]`` tensor at floating ``x,y`` pixels."""
    if image.ndim == 2:
        image_nchw = image[None, None]
        squeeze_channel = True
    elif image.ndim == 3:
        image_nchw = image.permute(2, 0, 1)[None]
        squeeze_channel = False
    else:
        raise ValueError(f"image must be [H,W] or [H,W,C], got {tuple(image.shape)}")

    h, w = image.shape[:2]
    x = pixel_xy[..., 0]
    y = pixel_xy[..., 1]
    grid_x = 2.0 * x / max(w - 1, 1) - 1.0
    grid_y = 2.0 * y / max(h - 1, 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1).reshape(1, -1, 1, 2)
    sampled = F.grid_sample(
        image_nchw.float(),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    sampled = sampled.squeeze(0).squeeze(-1).transpose(0, 1)
    if squeeze_channel:
        return sampled[:, 0].reshape(pixel_xy.shape[:-1])
    return sampled.reshape(*pixel_xy.shape[:-1], image.shape[-1])


def cycle_reprojection_error(
    xyz_world: torch.Tensor,
    source_pixel_xy: torch.Tensor,
    source_K: torch.Tensor,
    source_T_wc: torch.Tensor,
) -> torch.Tensor:
    pixel_back, z_back = project_world_to_view(xyz_world, source_K, source_T_wc)
    err = torch.linalg.norm(pixel_back - source_pixel_xy, dim=-1)
    return torch.where(z_back > 0, err, torch.full_like(err, float("inf")))
