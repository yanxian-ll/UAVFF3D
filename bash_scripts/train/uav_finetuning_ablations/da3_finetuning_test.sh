
#!/usr/bin/env bash

NUM_GPUS=$1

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


torchrun --nproc_per_node ${NUM_GPUS} \
  scripts/train.py \
  machine=aws \
  dataset=uavtrain_test \
  dataset.num_workers=12 \
  dataset.num_views=16 \
  loss=da3_loss \
  model=da3_train \
  model.model_config.hf_model_name=checkpoints/da3-large-1.1 \
  model/task=images_only \
  train_params=da3_finetune \
  train_params.lr=5e-06 \
  train_params.min_lr=5e-08 \
  train_params.submodule_configs.backbone.lr=1e-08 \
  train_params.submodule_configs.backbone.min_lr=1e-09 \
  train_params.epochs=10 \
  train_params.warmup_epochs=2 \
  train_params.accum_iter=8 \
  train_params.keep_freq=20 \
  train_params.max_num_of_imgs_per_gpu=16 \
  hydra.run.dir='${root_experiments_dir}/mapanything/training/da3_finetuning_test'
