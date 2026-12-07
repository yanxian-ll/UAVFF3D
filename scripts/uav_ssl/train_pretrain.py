#!/usr/bin/env python3
"""Train UAV SSL pretraining objectives from saved PretrainSample files."""

from __future__ import annotations

import argparse
from pathlib import Path

from mapanything.uav_ssl.training.offline_pretrain import (
    run_streaming_offline_pretrain,
    StreamingOfflinePretrainConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", nargs="+", required=True, help="PretrainSample .pt files, directories, or manifests.")
    parser.add_argument("--preset", default="e3", help="Experiment preset: e1/e2/e3/e4/e5/e6/l1/b0/b1/b2.")
    parser.add_argument("--output-dir", default="outputs/uav_ssl_pretrain")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--ema-momentum", type=float, default=0.996)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--max-samples-per-epoch", type=int, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--keep-only-latest", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_streaming_offline_pretrain(
        StreamingOfflinePretrainConfig(
            sample_sources=[Path(item) for item in args.samples],
            preset_name=args.preset,
            output_dir=args.output_dir,
            epochs=args.epochs,
            lr=args.lr,
            embed_dim=args.embed_dim,
            ema_momentum=args.ema_momentum,
            device=args.device,
            seed=args.seed,
            shuffle=not args.no_shuffle,
            max_samples_per_epoch=args.max_samples_per_epoch,
            grad_clip_norm=args.grad_clip_norm,
            checkpoint_every=args.checkpoint_every,
            resume_checkpoint=args.resume_checkpoint,
            keep_epoch_checkpoints=not args.keep_only_latest,
        )
    )
    for idx, epoch in enumerate(result.epoch_outputs, start=1):
        terms = ", ".join(f"{name}={value:.4f}" for name, value in sorted(epoch.mean_loss_terms.items()))
        print(f"epoch {idx}: loss={epoch.mean_loss:.4f}; {terms}")
    print(f"latest checkpoint: {result.output_dir / 'latest.pt'}")
    print(f"report: {result.report_path}")


if __name__ == "__main__":
    main()
