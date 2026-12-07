# Evaluation and reproduction

Run commands from the repository root after `python -m pip install -e .`. `scripts/evaluate.py` assembles explicit Hydra overrides from `configs/paper_methods.json` and invokes `benchmarking/dense_n_view/benchmark.py`.

## Models and checkpoints

Pi3, Pi3X, and VGGT wrapper implementations are in `mapanything/models/external/`. Install any additional dependencies required by the selected model. For DA3, install `python -m pip install ".[da3]"` after the main environment. This optional dependency installs the official [Depth Anything 3 source](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) at the revision pinned in `pyproject.toml`.

Use `--base-model /absolute/path` to override the local pretrained model directory for external models, and `--checkpoint /absolute/path/checkpoint.pth` for adapted state dictionaries. MapAnything uses `--checkpoint`. Inspect each model YAML and the method registry for the expected architecture, task, and weights. Download adapted Pi3, Pi3X, MapAnything, and VGGT weights from [UAVFF3D checkpoints](https://pan.baidu.com/s/1YlC9wrcAUJ8b4KaPTwA3wQ?pwd=1234), extraction code `1234`. Adapted presets otherwise reference the historical training paths under `$EXPERIMENTS_ROOT/mapanything/uav_training/`; these names are retained for compatibility. An upstream pretrained checkpoint is not a replacement for an adapted checkpoint.

Method suffixes `c`, `p`, and `cp` select intrinsics, poses, or both through the preset's task configuration; `_ft` selects adapted weights. Compare methods using the same data, view sampling, and protocol.

## Run controls

```bash
python scripts/evaluate.py --methods pi3x --dataset all --views 8 \
  --device cuda:0 --batch-size 1 --num-workers 4 \
  --base-model /absolute/path/to/pi3x --output-root outputs/pi3x_eval
```

Use `--dry-run` to inspect all resolved command arguments without importing models or writing results. `--override KEY=VALUE` can be repeated for advanced Hydra settings. Data and cache locations come from `configs/machine/aws.yaml` environment variables, despite the historical machine name. To use a local DINOv2 checkout set `LOCAL_DINO_REPO`; offline cached runs can set `TORCH_HUB_DISABLE_DOWNLOAD=true`.

Each run writes under `<output-root>/dense_<views>_view/<method>/repeat_<id>_seed<seed>/`, including logs, dataset JSON metrics, and `alignment_protocol.json`. Choose a new output root for new experiments; the benchmark can reuse compatible cached metrics in an existing run directory.

## Protocol

The default evaluator uses robust global Sim(3) geometry alignment (`points`). Camera and geometry errors are reported under this alignment; a separately aligned trajectory ATE is also available for comparison. Depth absolute metrics use sequence-level scale alignment. Alternative alignment modes change the protocol and should not be mixed in the same comparison. Inspect `alignment_protocol.json` and `configs/dense_n_view_benchmark.yaml` for each run. The point-cloud protocol uses 0.25 m voxel size and F-score thresholds of 1, 2, and 5 m.

The primary launchers use 8/16/24/32 views and sampling seed 777. The model seed is the view count; sampling seed is a separate control. Ordinary paper tables use `repeat_0_seed777`. Repeated-sampling tables use seeds 777–781 for `mapa_ft`, `mapa_ft_c`, `mapa_ft_p`, and `mapa_ft_cp`:

```bash
for repeat in 0 1 2 3 4; do
  python scripts/evaluate.py --methods mapa_ft --views 8 16 24 32 \
    --checkpoint /absolute/path/to/checkpoint-best.pth \
    --repeat-id "$repeat" --sampling-seed "$((777 + repeat))" \
    --output-root outputs/repeats
done
```

Use each method's matching adapted checkpoint when repeating other variants. Historical launchers remain in `bash_scripts/benchmark/uav_dense_n_view/`; `PAPER_REPEATS_DRY_RUN=1 bash bash_scripts/benchmark/uav_dense_n_view/run_paper_repeats.sh all 0` previews them without running evaluation.
