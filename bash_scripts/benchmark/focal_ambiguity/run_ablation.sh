#!/bin/bash
export HYDRA_FULL_ERROR=1

batch_size=4
num_views=16
seed=16
dataset=benchmark_518_a3dsynlfa

# images_only
python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=mapanything_v1 model/task=images_only model.encoder.uses_torch_hub=false \
    model.pretrained='${root_experiments_dir}/mapanything/training/mapa_finetuning_16v_6d_16ipg_2g_images_only/checkpoint-best.pth' \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/uav_mapa_images_only'

# csfm_only
python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=mapanything_v1 model/task=calibrated_sfm model.encoder.uses_torch_hub=false \
    model.pretrained='${root_experiments_dir}/mapanything/training/mapa_finetuning_16v_6d_16ipg_2g_csfm/checkpoint-best.pth' \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/uav_mapa_csfm_only'

# psfm_only
python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=mapanything_v1 model/task=posed_sfm model.encoder.uses_torch_hub=false \
    model.pretrained='${root_experiments_dir}/mapanything/training/mapa_finetuning_16v_6d_16ipg_2g_psfm/checkpoint-best.pth' \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/uav_mapa_psfm_only'


# psfm_only wohfov
python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=mapanything_v1 model/task=posed_sfm model.encoder.uses_torch_hub=false \
    model.pretrained='${root_experiments_dir}/mapanything/training/mapa_finetuning_16v_6d_16ipg_2g_psfm_wohfov/checkpoint-best.pth' \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/uav_mapa_psfm_only_wofov'

# psfm_only relpose
python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=mapanything_v1 model/task=posed_sfm model.encoder.uses_torch_hub=false \
    model.pretrained='${root_experiments_dir}/mapanything/training/mapa_finetuning_16v_6d_16ipg_2g_psfm_relpose/checkpoint-best.pth' \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/uav_mapa_psfm_only_relpose'

