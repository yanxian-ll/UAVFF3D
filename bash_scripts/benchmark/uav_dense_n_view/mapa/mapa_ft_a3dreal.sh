#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

export HYDRA_FULL_ERROR=1
export NUMEXPR_MAX_THREADS=16
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_evaluation_repeat_common.sh"

# If no cuda device is given, default to cuda_device=0
CUDA_DEVICE=${1:-0}

# batch size, views, dataset, seed
batch_sizes_and_views=(
    "4 8 benchmark_518_a3d_enrich_usegeo_us3d 8"
    "3 16 benchmark_518_a3d_enrich_usegeo_us3d 16"
    "2 24 benchmark_518_a3d_enrich_usegeo_us3d 24"
    "1 32 benchmark_518_a3d_enrich_usegeo_us3d 32"
)

# Loop through each combination
for combo in "${batch_sizes_and_views[@]}"; do
    # Split the string into batch_size and num_views
    read -r batch_size num_views dataset seed <<< "$combo"
    [[ -n "${EVAL_NUM_VIEWS_ONLY:-}" && "$num_views" != "$EVAL_NUM_VIEWS_ONLY" ]] && continue
    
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
        model=mapanything \
        model/task=images_only \
        model.encoder.uses_torch_hub=false \
        model.pretrained='${root_experiments_dir}/mapanything/uav_training/mapa_finetuning_16v_6d_16ipg_2g_mvs_a3dreal/checkpoint-best.pth' \
        "${EVAL_DATASET_SEED_OVERRIDES[@]}" \
        hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/dense_'"${num_views}"'_view/mapa_ft_a3dreal'"${EVAL_RUN_SUFFIX}"

    echo "Finished running $dataset with batch_size=$batch_size and num_views=$num_views"
done
