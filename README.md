# UAVFF3D

**UAVFF3D: A Geometry-Aware Benchmark for Feed-Forward UAV 3D Reconstruction**

A unified repository for UAVFF3D datasets, model adaptation, and benchmark evaluation. The benchmark evaluates camera recovery and dense reconstruction on UAVFF3D-Real, UAVFF3D-FA, UseGeo, and UrbanScene3D with 8, 16, 24, and 32 input views.

[Paper](https://arxiv.org/abs/2605.17942) · [Dataset](https://pan.baidu.com/s/1dtJSMww0NXRS1Wv2qOFhMA?pwd=1234) · [Adapted checkpoints](https://pan.baidu.com/s/1YlC9wrcAUJ8b4KaPTwA3wQ?pwd=1234)

![UAVFF3D overview](assets/uavff3d-overview.png)

UAVFF3D is a geometry-aware real-synthetic benchmark for UAV photogrammetric acquisition. It studies oblique-view degradation, horizontal field-of-view (hFOV)-height ambiguity, and consistency between predicted cameras and dense scene geometry. Real and synthetic UAV scenes support domain adaptation; controlled geometry diagnostics expose camera and metric-scale failure modes.

## Datasets


UAVFF3D contains three complementary components.

All dataset components are available through one Baidu Netdisk share:
[UAVFF3D](https://pan.baidu.com/s/1dtJSMww0NXRS1Wv2qOFhMA?pwd=1234), extraction code: `1234`.

| Component | Description | Main Use | Status |
| --- | --- | --- | --- |
| **UAVFF3D-Real** | Real UAV imagery with reconstruction supervision and LiDAR-supported real-world test scenes. | Real-world evaluation and UAV-domain adaptation. | Released |
| **UAVFF3D-Syn** | Controllable synthetic UAV data rendered from textured 3D assets with diverse flight heights, hFOVs, nadir views, oblique views, and irregular trajectories. | Camera-geometry coverage and synthetic UAV-domain adaptation. | Released |
| **UAVFF3D-FA** | Controlled hFOV-height diagnostic split where hFOV and flight height are changed while the image footprint remains approximately comparable. | Projection-geometry and metric-scale robustness diagnosis. | Released |

Implementation-level synthetic subsets may be organized as:

```text
UAVFF3D-Syn-L/
UAVFF3D-Syn-S/
```

These two folders correspond to the large-scale and small/local synthetic subsets of **UAVFF3D-Syn**.

Suggested local layout after downloading or preparing data:

```text
UAVFF3D_DATA_ROOT/
  UAVFF3D-Real/
  UAVFF3D-Syn-L/
  UAVFF3D-Syn-S/
  UAVFF3D-FA/
metadata/
```

See [data setup and scene format](docs/DATA.md) for dataset layout, camera conventions, and evaluation split metadata. UAVFF3D-FA is reserved for evaluation and must not be used for fine-tuning.

## Install

Clone the repository and install the framework:

```bash
git clone https://github.com/yanxian-ll/UAVFF3D.git uavff3d
cd uavff3d

conda create -n uavff3d python=3.10 -y
conda activate uavff3d
python -m pip install -e .
```

The project pins PyTorch 2.5.0, torchvision 0.20.0, and xformers 0.0.28.post2. GPU evaluation requires a compatible NVIDIA driver. Optional model dependencies and base weights must also be installed; see [evaluation](docs/EVALUATION.md).

## Prepare data and weights

Prepare the WAI scene files and dataset metadata described in [data setup](docs/DATA.md). Point the evaluator at your own directories:

```bash
export DATA_ROOT=/absolute/path/to/datasets
export METADATA_ROOT=/absolute/path/to/metadata
export CHECKPOINTS_ROOT=/absolute/path/to/checkpoints
export EXPERIMENTS_ROOT=/absolute/path/to/adaptation_experiments
```

Download the datasets and metadata from [UAVFF3D data](https://pan.baidu.com/s/1dtJSMww0NXRS1Wv2qOFhMA?pwd=1234) and adapted Pi3, Pi3X, MapAnything, and VGGT weights from [UAVFF3D checkpoints](https://pan.baidu.com/s/1YlC9wrcAUJ8b4KaPTwA3wQ?pwd=1234). Both shares use extraction code `1234`.

## Evaluate

Inspect the command first, then run it with `--dry-run` removed:

```bash
python scripts/evaluate.py --methods vggt --dataset uavff3d_real \
  --views 8 --base-model /absolute/path/to/vggt \
  --output-root outputs/my_evaluation --dry-run
```

Evaluate an adapted MapAnything checkpoint with camera intrinsics and poses:

```bash
python scripts/evaluate.py --methods mapa_ft_cp --views 8 16 24 32 \
  --checkpoint /absolute/path/to/checkpoint-best.pth \
  --output-root outputs/my_evaluation
```

Use `--methods` to select methods, `--dataset` to select one dataset (default: all four), and `--batch-size` to reduce GPU memory use. Run `python scripts/evaluate.py --help` for all options. Method presets are in [configs/paper_methods.json](configs/paper_methods.json).

## Repository

- `benchmarking/dense_n_view/`: evaluation and metric computation.
- `mapanything/`: datasets, model wrappers, geometry, metrics, and adaptation code.
- `configs/`: datasets, models, evaluation, and training configurations.
- `bash_scripts/benchmark/uav_dense_n_view/`: paper launchers and sampling repeats.
- `scripts/evaluate.py`: portable evaluation entry point.
- `data_processing/`: WAI processing utilities; see its [README](data_processing/README.md).
- [train.md](train.md): UAV model adaptation and training launchers.

## Attribution and license

- **Code:** [Apache License 2.0](LICENSE). This framework builds on MapAnything; retain upstream copyright notices and [NOTICE](NOTICE).
- **Released UAVFF3D-Real and derived UAVFF3D-Syn data:** [CC BY-NC 4.0](LICENSE-DATA.md), allowing sharing and adaptation for noncommercial purposes with attribution and an indication of changes.
- **Original assets, external datasets, and model checkpoints:** their respective release terms apply. Original meshes, textures, full-resolution UAV images, and raw LiDAR point clouds are not redistributed.

## Citation


If you use UAVFF3D, the data processing pipeline, or the fine-tuning/evaluation framework, please cite the paper.

```bibtex
@misc{yang2026uavff3d,
      title={UAVFF3D: A Geometry-Aware Benchmark for Feed-Forward UAV 3D Reconstruction},
      author={Xiang Yang and Yongli Wang and HaiFeng Li and Yunsheng Zhang},
      year={2026},
      eprint={2605.17942},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.17942},
}
```
