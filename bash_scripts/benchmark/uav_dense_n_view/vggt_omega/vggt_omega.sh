#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

set -euo pipefail

export HYDRA_FULL_ERROR=1
export NUMEXPR_MAX_THREADS=16

# If no cuda device is given, default to cuda_device=0
CUDA_DEVICE=${1:-0}
VGGT_OMEGA_CHECKPOINT=${VGGT_OMEGA_CHECKPOINT:-"checkpoints/vggt-omega/vggt_omega_1b_512.pt"}

# batch size, views, dataset, seed
# Use benchmark_512_a3d_enrich_usegeo_us3d because VGGT-Omega requires all
# input H/W to be divisible by patch_size=16.
batch_sizes_and_views=(
    "4 8 benchmark_512_a3d_enrich_usegeo_us3d 8"
    "3 16 benchmark_512_a3d_enrich_usegeo_us3d 16"
    "2 24 benchmark_512_a3d_enrich_usegeo_us3d 24"
    "1 32 benchmark_512_a3d_enrich_usegeo_us3d 32"
)

# Loop through each combination
for combo in "${batch_sizes_and_views[@]}"; do
    # Split the string into batch_size, num_views, dataset, and seed
    read -r batch_size num_views dataset seed <<< "$combo"

    echo "Running $dataset with batch_size=$batch_size and num_views=$num_views, seed=$seed"

    python3 \
        benchmarking/dense_n_view/benchmark.py \
        machine=aws \
        seed=$seed \
        cuda_device=${CUDA_DEVICE} \
        compute_abs_metrics=true \
        save_n_fused_ply=0 \
        dataset=$dataset \
        dataset.num_workers=12 \
        dataset.num_views=$num_views \
        batch_size=$batch_size \
        model=vggt_omega \
        model.model_config.load_pretrained_weights=true \
        model.model_config.checkpoint_path="${VGGT_OMEGA_CHECKPOINT}" \
        model.model_config.strict_checkpoint=true \
        model.model_config.frames_chunk_size=8 \
        hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/dense_'"${num_views}"'_view/vggt_omega'

    echo "Finished running $dataset with batch_size=$batch_size and num_views=$num_views"
done
