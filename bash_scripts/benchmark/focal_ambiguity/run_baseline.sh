#!/bin/bash
export HYDRA_FULL_ERROR=1

batch_size=2
num_views=16
seed=16
dataset=benchmark_518_a3dsynlfa


# 不带先验
python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=da3 model/task=images_only \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/da3'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=hunyuan model/task=images_only \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/hunyuan'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=mapanything model/task=images_only model.encoder.uses_torch_hub=false \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/mapanything'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=pi3x model/task=images_only \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/pi3x'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=vggt \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/vggt'

# 微调模型
python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=da3 model/task=images_only \
    model.pretrained='${root_experiments_dir}/mapanything/training/da3_finetuning_16v_6d_16ipg_2g/checkpoint-best.pth' \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/da3_fintune'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=mapanything_v1 model/task=images_only model.encoder.uses_torch_hub=false \
    model.pretrained='${root_experiments_dir}/mapanything/training/mapa_finetuning_16v_6d_16ipg_2g_finetune_heads_only_5e-07/checkpoint-best.pth' \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/mapanything_finetune_heads_only_5e-07'



# 带先验 calibrated_sfm
python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=hunyuan model/task=calibrated_sfm \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/hunyuan_csfm'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=mapanything model/task=calibrated_sfm model.encoder.uses_torch_hub=false \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/mapanything_csfm'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=pi3x model/task=calibrated_sfm \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/pi3x_csfm'

# 带先验 posed_sfm
python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=hunyuan model/task=posed_sfm \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/hunyuan_psfm'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=mapanything model/task=posed_sfm model.encoder.uses_torch_hub=false \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/mapanything_psfm'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=pi3x model/task=posed_sfm \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/pi3x_psfm'



# 带先验 mvs
python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=da3 model/task=mvs \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/da3_mvs'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=hunyuan model/task=mvs \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/hunyuan_mvs'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=mapanything model/task=mvs model.encoder.uses_torch_hub=false \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/mapanything_mvs'

python3 benchmarking/dense_n_view/benchmark.py \
    machine=aws seed=$seed dataset=$dataset dataset.num_workers=12 dataset.num_views=$num_views batch_size=$batch_size \
    compute_abs_metrics=true save_n_fused_ply=3 \
    model=pi3x model/task=mvs \
    hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking_focal_ambiguilty/pi3x_mvs'
