#!/usr/bin/env bash
NUM_GPUS=$1

export HYDRA_FULL_ERROR=1
export NCCL_DEBUG=INFO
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
  dataset=uavtrain_6d_518_many_ar_16ipg_2g \
  dataset.num_workers=12 \
  dataset.num_views=8 \
  loss=hunyuan_loss \
  model=hunyuan_train \
  model.model_config.hf_model_name=checkpoints/HunyuanWorld-Mirror \
  model/task=mvs_training \
  train_params=hunyuan_finetune \
  train_params.epochs=10 \
  train_params.warmup_epochs=2 \
  train_params.accum_iter=8 \
  train_params.keep_freq=3 \
  train_params.max_num_of_imgs_per_gpu=16 \
  hydra.run.dir='${root_experiments_dir}/mapanything/uav_training/hy_finetuning_8v_6d_16ipg_2g_mvs'
