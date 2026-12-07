#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

#### 在 A3D 数据集上微调后
export HYDRA_FULL_ERROR=1

# batch size, views, dataset, seed
batch_sizes_and_views=(
    # "40 2 benchmark_518_a3d_bmvs_usegeo 2"
    # "20 4 benchmark_518_a3d_bmvs_usegeo 4"
    # "10 8 benchmark_518_a3d_bmvs_usegeo 8"
    "5 16 benchmark_518_a3d_bmvs_usegeo 16"
    # "3 24 benchmark_518_a3d_bmvs_usegeo 24"
    # "2 32 benchmark_518_a3d_bmvs_usegeo 32"
)

# Loop through each combination
for combo in "${batch_sizes_and_views[@]}"; do
    # Split the string into batch_size and num_views
    read -r batch_size num_views dataset seed <<< "$combo"
    
    echo "Running $dataset with batch_size=$batch_size and num_views=$num_views, seed=$seed"

    python3 \
        benchmarking/dense_n_view/benchmark.py \
        machine=aws \
        seed=$seed \
        compute_abs_metrics=true \
        save_n_fused_ply=3 \
        dataset=$dataset \
        dataset.num_workers=12 \
        dataset.num_views=$num_views \
        batch_size=$batch_size \
        model=mapanything_v1 \
        model/task=images_only \
        model.encoder.uses_torch_hub=false \
        model.pretrained='${root_experiments_dir}/mapanything/training/mapa_finetuning_16v_6d_16ipg_2g_finetune_heads_only_5e-07_test/checkpoint-last.pth' \
        hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/dense_'"${num_views}"'_view/uav_mapa_head_only_5e-07_test'

    echo "Finished running $dataset with batch_size=$batch_size and num_views=$num_views"
done

