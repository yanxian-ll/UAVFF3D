# UAVFF3D model adaptation

Install this repository and prepare the training scenes, split/covisibility metadata, and base weights as described in the [README](README.md) and [data setup](docs/DATA.md). The complete paper presets are under `bash_scripts/train/uav_finetuning/`; they cover MapAnything, VGGT, Pi3, and Pi3X, including training-source ablations. UAVFF3D-FA is reserved for evaluation.

## Train on a local machine

The following MapAnything configuration uses the same model, data, loss, and optimizer settings as the UAV launcher, without cluster-specific CUDA module or EFA setup:

```bash
torchrun --nproc_per_node 2 scripts/train.py \
  machine=aws dataset=uavtrain_6d_518_many_ar_16ipg_2g \
  dataset.num_workers=12 dataset.num_views=8 \
  loss=overall_loss_highpm_plus_rel_pose_no_conf \
  model=mapanything model/task=mvs_training \
  model.encoder.gradient_checkpointing=true \
  model.info_sharing.module_args.gradient_checkpointing=true \
  model.pred_head.gradient_checkpointing=true \
  model.pretrained=/absolute/path/to/map-anything.pth \
  train_params=finetune_with_lower_encoder_lr \
  train_params.lr=5e-06 train_params.min_lr=5e-08 \
  train_params.submodule_configs.encoder.lr=1e-07 \
  train_params.submodule_configs.encoder.min_lr=1e-09 \
  train_params.epochs=10 train_params.warmup_epochs=2 \
  train_params.accum_iter=8 train_params.keep_freq=3 \
  train_params.max_num_of_imgs_per_gpu=16 \
  hydra.run.dir=/absolute/path/to/new_training_run
```

Set `DATA_ROOT`, `METADATA_ROOT`, `CHECKPOINTS_ROOT`, and `EXPERIMENTS_ROOT` for your machine. Adjust the GPU count and accumulation settings to your hardware; changes to effective batch size may affect reproduction. Paper shell launchers contain cluster-specific module/EFA settings; use their model and optimizer overrides with `torchrun` on other systems.

## Evaluate adapted weights

Use the appropriate method preset and a matching checkpoint:

```bash
python scripts/evaluate.py --methods mapa_ft_cp \
  --checkpoint /absolute/path/to/checkpoint-best.pth \
  --views 8 16 24 32 --output-root outputs/adapted_evaluation
```

Adapted Pi3, Pi3X, MapAnything, and VGGT checkpoints are available from [UAVFF3D checkpoints](https://pan.baidu.com/s/1YlC9wrcAUJ8b4KaPTwA3wQ?pwd=1234), extraction code `1234`. See [evaluation](docs/EVALUATION.md) for input priors and metric alignment.
