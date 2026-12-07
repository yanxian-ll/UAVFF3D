#!/usr/bin/env python3
"""Evaluate UAVFF3D paper methods using portable, explicit benchmark settings."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/paper_methods.json"
DATASETS = {
    "uavff3d_real": ("a3dreal_wai", "A3DRealWAI", 270),
    "uavff3d_fa": ("a3dsynl_fa_wai", "A3DSynLargeFAWAI", 160),
    "usegeo": ("usegeo_wai", "UseGeoWAI", 60),
    "urbanscene3d": ("urbanscene3d_wai", "UrbanScene3DWAI", 120),
}


def load_presets():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parse_args(argv=None):
    presets = load_presets()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods", nargs="+", choices=sorted(presets), default=["vggt"])
    p.add_argument("--views", nargs="+", type=positive_int, default=[8, 16, 24, 32])
    p.add_argument("--device", default="cuda:0", help="Torch device; paper runs use CUDA.")
    p.add_argument("--batch-size", type=positive_int, default=None)
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--sampling-seed", type=int, default=777)
    p.add_argument("--repeat-id", type=int, default=0)
    p.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs/uavff3d_evaluation")
    p.add_argument("--checkpoint", type=Path, help="Override the model state_dict checkpoint.")
    p.add_argument("--base-model", type=Path, help="Override Pi3/Pi3X/VGGT/DA3 base weights.")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE", help="Additional Hydra override; repeat as needed.")
    p.add_argument("--dry-run", action="store_true", help="Print commands without importing models or writing results.")
    args = p.parse_args(argv)
    if args.num_workers < 0 or args.repeat_id < 0:
        p.error("--num-workers and --repeat-id must be nonnegative")
    if any("=" not in item for item in args.override):
        p.error("each --override must have the form KEY=VALUE")
    return args


def hydra_string(value):
    # Quote Hydra strings separately from shell display quoting.
    return json.dumps(str(value))


def commands_for(args):
    presets = load_presets()
    for method in args.methods:
        model_overrides = [
            value.replace("=checkpoints/", "=${root_pretrained_checkpoints_dir}/")
            for value in presets[method]["overrides"]
        ]
        model = next(value.split("=", 1)[1] for value in model_overrides if value.startswith("model="))
        for views in args.views:
            batch = args.batch_size or {8: 4, 16: 3, 24: 2, 32: 1}.get(views, 1)
            output = args.output_root.expanduser().resolve() / f"dense_{views}_view" / method / f"repeat_{args.repeat_id}_seed{args.sampling_seed}"
            command = [
                sys.executable, str(ROOT / "benchmarking/dense_n_view/benchmark.py"),
                "machine=aws", "dataset=benchmark_518_a3d_enrich_usegeo_us3d",
                f"seed={views}", f"device={args.device}", "cuda_device=null",
                "compute_abs_metrics=true", "save_n_fused_ply=0",
                f"dataset.num_views={views}", f"dataset.num_workers={args.num_workers}",
                f"batch_size={batch}", *model_overrides,
            ]
            for group in [*DATASETS.values(), ("enrich_wai", None, None)]:
                command.append(f"dataset.{group[0]}.test.seed={args.sampling_seed}")
            if args.dataset != "all":
                group, _class, count = DATASETS[args.dataset]
                command.append('dataset.test_dataset=' + hydra_string(f"+ {count} @ ${{dataset.{group}.test.dataset_str}}"))
            if args.checkpoint:
                command.append("model.pretrained=" + hydra_string(args.checkpoint.expanduser().resolve()))
            if args.base_model:
                if model == "mapanything":
                    raise ValueError("MapAnything uses --checkpoint; --base-model is for external model wrappers.")
                field = "hf_model_name" if model == "da3" else "pretrained_model_name_or_path"
                command.append(f"model.model_config.{field}=" + hydra_string(args.base_model.expanduser().resolve()))
            command += ["hydra.run.dir=" + hydra_string(output), *args.override]
            yield command


def main(argv=None):
    args = parse_args(argv)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    env.setdefault("HYDRA_FULL_ERROR", "1")
    try:
        for command in commands_for(args):
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=ROOT, env=env, check=True)
    except (ValueError, subprocess.CalledProcessError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
