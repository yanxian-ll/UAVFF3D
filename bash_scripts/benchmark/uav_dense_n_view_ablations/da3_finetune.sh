#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

export HYDRA_FULL_ERROR=1

# batch size, views, dataset, seed
batch_sizes_and_views=(
    # "30 2 benchmark_518_a3d_bmvs_usegeo 2"
    # "15 4 benchmark_518_a3d_bmvs_usegeo 4"
    # "8 8 benchmark_518_a3d_bmvs_usegeo 8"
    "4 16 benchmark_518_a3d_bmvs_usegeo 16"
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
        model=da3 \
        model/task=images_only \
        model.pretrained='${root_experiments_dir}/mapanything/training/da3_finetuning_test/checkpoint-last.pth' \
        hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/dense_'"${num_views}"'_view/da3_finetune_test_10'

    echo "Finished running $dataset with batch_size=$batch_size and num_views=$num_views"
done
