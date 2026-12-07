#!/usr/bin/env python3
"""Build UAV SSL PretrainSample files from saved VGGTCache files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mapanything.uav_ssl.datasets.pretrain_sample import (
    build_pretrain_sample_from_cache,
    PointmapBuildConfig,
    save_pretrain_sample,
)
from mapanything.uav_ssl.datasets.vggt_cache import VGGTCache
from mapanything.uav_ssl.geometry.correspondence import CorrespondenceConfig
from mapanything.uav_ssl.geometry.postprocess import PostprocessConfig
from mapanything.uav_ssl.geometry.robust_fusion import FusionConfig
from mapanything.uav_ssl.geometry.track_builder import TrackBuilderConfig
from mapanything.uav_ssl.training.offline_pretrain import discover_pretrain_sample_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caches", nargs="+", required=True, help="VGGTCache .pt files, directories, or manifests.")
    parser.add_argument("--output-dir", required=True, help="Directory for generated PretrainSample .pt files.")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--conf-min", type=float, default=0.1)
    parser.add_argument("--border", type=int, default=2)
    parser.add_argument("--depth-grad-max", type=float, default=None)
    parser.add_argument("--repr-thresh", type=float, default=1.5)
    parser.add_argument("--cycle-thresh", type=float, default=2.0)
    parser.add_argument("--depth-abs-thresh", type=float, default=0.05)
    parser.add_argument("--depth-rel-thresh", type=float, default=0.02)
    parser.add_argument("--lookup-radius", type=int, default=1)
    parser.add_argument("--reliable-weight-min", type=float, default=0.05)
    parser.add_argument("--min-edge-weight", type=float, default=0.05)
    parser.add_argument("--max-diameter", type=float, default=0.15)
    parser.add_argument("--max-center-dist", type=float, default=0.12)
    parser.add_argument("--singleton-conf-min", type=float, default=0.5)
    parser.add_argument("--no-singletons", action="store_true")
    parser.add_argument("--voxel-size", type=float, default=0.0)
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument("--no-normalize-scale", action="store_true")
    parser.add_argument("--no-estimate-normals", action="store_true")
    parser.add_argument("--manifest-name", default="samples.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_paths = discover_pretrain_sample_paths([Path(item) for item in args.caches])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pointmap_cfg = PointmapBuildConfig(
        stride=args.stride,
        conf_min=args.conf_min,
        border=args.border,
        depth_grad_max=args.depth_grad_max,
    )
    correspondence_cfg = CorrespondenceConfig(
        repr_thresh=args.repr_thresh,
        cycle_thresh=args.cycle_thresh,
        depth_abs_thresh=args.depth_abs_thresh,
        depth_rel_thresh=args.depth_rel_thresh,
        lookup_radius=args.lookup_radius,
        reliable_weight_min=args.reliable_weight_min,
        border=args.border,
    )
    track_cfg = TrackBuilderConfig(
        min_edge_weight=args.min_edge_weight,
        max_diameter=args.max_diameter,
        max_center_dist=args.max_center_dist,
    )
    fusion_cfg = FusionConfig(
        singleton_conf_min=args.singleton_conf_min,
        include_singletons=not args.no_singletons,
    )
    postprocess_cfg = PostprocessConfig(
        voxel_size=args.voxel_size,
        max_points=args.max_points,
        normalize_scale=not args.no_normalize_scale,
        estimate_normals=not args.no_estimate_normals,
    )

    sample_entries = []
    for idx, cache_path in enumerate(cache_paths):
        cache = VGGTCache.load(cache_path)
        sample = build_pretrain_sample_from_cache(
            cache,
            pointmap_cfg=pointmap_cfg,
            correspondence_cfg=correspondence_cfg,
            track_cfg=track_cfg,
            fusion_cfg=fusion_cfg,
            postprocess_cfg=postprocess_cfg,
        )
        sample_path = output_dir / f"{cache_path.stem}_sample_{idx:06d}.pt"
        save_pretrain_sample(sample, sample_path)
        sample_entries.append(
            {
                "path": str(sample_path),
                "cache_path": str(cache_path),
                "diagnostics": sample.diagnostics,
            }
        )
        print(f"[{idx + 1}/{len(cache_paths)}] wrote {sample_path}")

    manifest_path = output_dir / args.manifest_name
    manifest_path.write_text(json.dumps({"samples": sample_entries}, indent=2, sort_keys=True))
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
