"""Small post-processing utilities for canonical clouds."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from mapanything.uav_ssl.datasets.point_record import CanonicalCloud


@dataclass
class PostprocessConfig:
    min_confidence: float = 0.0
    min_support_count: int = 1
    max_residual: float | None = None
    voxel_size: float = 0.0
    max_points: int | None = None
    spatial_sample_voxel_size: float | None = None
    normalize_scale: bool = True
    estimate_normals: bool = True
    normal_k: int = 16
    normal_orient_towards: torch.Tensor | None = None


@dataclass
class PostprocessResult:
    cloud: CanonicalCloud
    transform: dict[str, torch.Tensor] = field(default_factory=dict)
    diagnostics: dict[str, float | int] = field(default_factory=dict)


def normalize_scene_scale(cloud: CanonicalCloud, eps: float = 1e-6) -> tuple[CanonicalCloud, dict[str, torch.Tensor]]:
    if len(cloud) == 0:
        return cloud, {
            "center": torch.zeros(3, device=cloud.xyz.device),
            "scale": torch.ones((), device=cloud.xyz.device),
        }
    center = cloud.xyz.mean(dim=0)
    centered = cloud.xyz - center
    scale = torch.linalg.norm(centered, dim=-1).quantile(0.95).clamp_min(eps)
    normalized = CanonicalCloud(
        xyz=centered / scale,
        rgb=cloud.rgb,
        confidence=cloud.confidence,
        support_count=cloud.support_count,
        residual=cloud.residual / scale,
        obs_to_canonical=dict(cloud.obs_to_canonical),
        canonical_to_obs=list(cloud.canonical_to_obs),
        normal=cloud.normal,
    )
    return normalized, {"center": center, "scale": scale}


def estimate_normals_pca(
    xyz: torch.Tensor,
    k: int = 16,
    orient_towards: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Estimate normals with local PCA.

    ``orient_towards`` can be a camera/up reference point. When provided, normal
    signs are flipped so they point toward that reference on average.
    """
    if xyz.ndim != 2 or xyz.shape[-1] != 3:
        raise ValueError("xyz must be [N,3]")
    n = int(xyz.shape[0])
    if n == 0:
        return xyz.new_empty((0, 3))
    if n < 3:
        fallback = xyz.new_zeros((n, 3))
        fallback[:, 2] = 1.0
        return fallback

    k = min(max(int(k), 3), n)
    dist = torch.cdist(xyz.float(), xyz.float())
    neighbor_idx = torch.topk(dist, k=k, largest=False).indices
    neighbors = xyz[neighbor_idx]
    centered = neighbors - neighbors.mean(dim=1, keepdim=True)
    cov = centered.transpose(1, 2) @ centered / max(k - 1, 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    normals = eigvecs[..., 0]
    normals = F.normalize(normals, dim=-1, eps=eps)

    if orient_towards is not None:
        ref = orient_towards.to(device=xyz.device, dtype=xyz.dtype)
        direction = ref.reshape(1, 3) - xyz
        flip = torch.sum(normals * direction, dim=-1) < 0
        normals = torch.where(flip[:, None], -normals, normals)
    # Make sign deterministic even without an orientation reference.
    else:
        flip = normals[:, 2] < 0
        normals = torch.where(flip[:, None], -normals, normals)
    return normals


def with_estimated_normals(
    cloud: CanonicalCloud,
    k: int = 16,
    orient_towards: torch.Tensor | None = None,
) -> CanonicalCloud:
    normals = estimate_normals_pca(cloud.xyz, k=k, orient_towards=orient_towards)
    return CanonicalCloud(
        xyz=cloud.xyz,
        rgb=cloud.rgb,
        confidence=cloud.confidence,
        support_count=cloud.support_count,
        residual=cloud.residual,
        obs_to_canonical=dict(cloud.obs_to_canonical),
        canonical_to_obs=list(cloud.canonical_to_obs),
        normal=normals,
    )


def voxel_downsample_indices(xyz: torch.Tensor, voxel_size: float) -> torch.Tensor:
    if voxel_size <= 0:
        return torch.arange(xyz.shape[0], device=xyz.device)
    if xyz.numel() == 0:
        return torch.empty((0,), device=xyz.device, dtype=torch.long)
    keys = torch.floor(xyz / voxel_size).long()
    _, inverse = torch.unique(keys, dim=0, return_inverse=True)
    keep = []
    for voxel_id in range(int(inverse.max().item()) + 1):
        keep.append(int(torch.nonzero(inverse == voxel_id, as_tuple=False)[0].item()))
    return torch.tensor(keep, device=xyz.device, dtype=torch.long)


def select_canonical_cloud(cloud: CanonicalCloud, indices: torch.Tensor) -> CanonicalCloud:
    indices = indices.to(device=cloud.xyz.device, dtype=torch.long)
    canonical_to_obs = [cloud.canonical_to_obs[int(old_idx)] for old_idx in indices.cpu().tolist()]
    obs_to_canonical = {}
    for new_idx, provenance in enumerate(canonical_to_obs):
        for _view_id, _pixel_xy, obs_id, _weight in provenance:
            obs_to_canonical[int(obs_id)] = new_idx
    normal = None if cloud.normal is None else cloud.normal[indices]
    return CanonicalCloud(
        xyz=cloud.xyz[indices],
        rgb=cloud.rgb[indices],
        confidence=cloud.confidence[indices],
        support_count=cloud.support_count[indices],
        residual=cloud.residual[indices],
        obs_to_canonical=obs_to_canonical,
        canonical_to_obs=canonical_to_obs,
        normal=normal,
    )


def voxel_downsample_cloud(cloud: CanonicalCloud, voxel_size: float) -> CanonicalCloud:
    keep = voxel_downsample_indices(cloud.xyz, voxel_size=voxel_size)
    return select_canonical_cloud(cloud, keep)


def filter_canonical_cloud(
    cloud: CanonicalCloud,
    min_confidence: float = 0.0,
    min_support_count: int = 1,
    max_residual: float | None = None,
) -> CanonicalCloud:
    keep = (cloud.confidence >= float(min_confidence)) & (cloud.support_count >= int(min_support_count))
    if max_residual is not None:
        keep &= cloud.residual <= float(max_residual)
    return select_canonical_cloud(cloud, torch.nonzero(keep, as_tuple=False).flatten())


def spatial_balanced_sample_indices(
    xyz: torch.Tensor,
    max_points: int,
    voxel_size: float | None = None,
    score: torch.Tensor | None = None,
) -> torch.Tensor:
    if max_points <= 0:
        return torch.empty((0,), device=xyz.device, dtype=torch.long)
    n = int(xyz.shape[0])
    if n <= max_points:
        return torch.arange(n, device=xyz.device, dtype=torch.long)
    if voxel_size is None or voxel_size <= 0:
        bbox = xyz.max(dim=0).values - xyz.min(dim=0).values
        diag = torch.linalg.norm(bbox).clamp_min(1e-6)
        voxel_size = float(diag.item()) / max(float(max_points) ** (1.0 / 3.0), 1.0)
    score_cpu = (
        score.detach().cpu().float()
        if score is not None
        else torch.zeros(n, dtype=torch.float32)
    )
    keys = torch.floor((xyz - xyz.min(dim=0).values) / float(voxel_size)).long().cpu()
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for idx, key in enumerate(keys.tolist()):
        buckets.setdefault(tuple(int(item) for item in key), []).append(idx)
    for key, indices in buckets.items():
        buckets[key] = sorted(indices, key=lambda idx: float(score_cpu[idx]), reverse=True)

    selected = []
    active_keys = sorted(buckets)
    while active_keys and len(selected) < max_points:
        next_active = []
        for key in active_keys:
            if not buckets[key]:
                continue
            selected.append(buckets[key].pop(0))
            if buckets[key]:
                next_active.append(key)
            if len(selected) >= max_points:
                break
        active_keys = next_active
    return torch.tensor(selected, device=xyz.device, dtype=torch.long)


def max_point_sample_cloud(
    cloud: CanonicalCloud,
    max_points: int,
    voxel_size: float | None = None,
) -> CanonicalCloud:
    keep = spatial_balanced_sample_indices(
        cloud.xyz,
        max_points=max_points,
        voxel_size=voxel_size,
        score=cloud.confidence,
    )
    return select_canonical_cloud(cloud, keep)


def postprocess_canonical_cloud(
    cloud: CanonicalCloud,
    cfg: PostprocessConfig | None = None,
) -> PostprocessResult:
    cfg = cfg or PostprocessConfig()
    diagnostics: dict[str, float | int] = {"input_points": len(cloud)}

    processed = filter_canonical_cloud(
        cloud,
        min_confidence=cfg.min_confidence,
        min_support_count=cfg.min_support_count,
        max_residual=cfg.max_residual,
    )
    diagnostics["after_filter_points"] = len(processed)

    if cfg.voxel_size > 0:
        processed = voxel_downsample_cloud(processed, cfg.voxel_size)
    diagnostics["after_voxel_points"] = len(processed)

    if cfg.max_points is not None and len(processed) > int(cfg.max_points):
        processed = max_point_sample_cloud(
            processed,
            max_points=int(cfg.max_points),
            voxel_size=cfg.spatial_sample_voxel_size,
        )
    diagnostics["after_max_points"] = len(processed)

    transform = {
        "center": torch.zeros(3, device=processed.xyz.device),
        "scale": torch.ones((), device=processed.xyz.device),
    }
    if cfg.normalize_scale:
        processed, transform = normalize_scene_scale(processed)
    diagnostics["output_points"] = len(processed)

    if cfg.estimate_normals:
        processed = with_estimated_normals(
            processed,
            k=cfg.normal_k,
            orient_towards=cfg.normal_orient_towards,
        )
    diagnostics["has_normals"] = int(processed.normal is not None)
    return PostprocessResult(cloud=processed, transform=transform, diagnostics=diagnostics)
