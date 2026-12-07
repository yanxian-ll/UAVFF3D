#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

set -euo pipefail

NUM_GPUS=${1:-1}

# Logging Configs
export HYDRA_FULL_ERROR=1
export NCCL_DEBUG=INFO

# AWS Multi-Node Configs
export OMP_NUM_THREADS=24
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FI_PROVIDER=efa
export FI_EFA_USE_DEVICE_RDMA=1
export FI_EFA_FORK_SAFE=1
export FI_EFA_SET_CUDA_SYNC_MEMOPS=0
export NCCL_BUFFSIZE=8388608
export NCCL_P2P_NET_CHUNKSIZE=524288

# VGGT-Omega uses patch_size=16. Use the dedicated 512/16ps UAV dataset
# config so the wrapper only needs to validate input H/W instead of resizing.
torchrun --nproc_per_node ${NUM_GPUS} \
    scripts/train.py \
    machine=aws \
    dataset=uavtrain_6d_512_many_ar_16ps_16ipg_2g \
    dataset.num_workers=12 \
    dataset.num_views=8 \
    dataset.min_num_views=2 \
    dataset.principal_point_centered=true \
    loss=vggt_loss \
    model=vggt_omega \
    train_params=vggt_omega_finetune \
    train_params.lr=5e-06 \
    train_params.min_lr=5e-08 \
    'train_params.submodule_configs={model.aggregator.patch_embed:{lr:1e-07,min_lr:1e-09}}' \
    train_params.epochs=10 \
    train_params.warmup_epochs=2 \
    train_params.accum_iter=16 \
    train_params.keep_freq=3 \
    train_params.max_num_of_imgs_per_gpu=8 \
    hydra.run.dir='${root_experiments_dir}/mapanything/uav_training/vggt_omega_8v_6d_16ipg_2g'
