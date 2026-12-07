# Data setup

The evaluator consumes WAI scenes with images, camera intrinsics, camera-to-world poses, and depth, together with dataset split/covisibility metadata. Raw RGB folders alone are insufficient for benchmark metrics. See [WAI processing](../data_processing/README.md) and each loader in `mapanything/datasets/wai/` for the expected schema.

## Download and components

[Download UAVFF3D data](https://pan.baidu.com/s/1dtJSMww0NXRS1Wv2qOFhMA?pwd=1234), extraction code: `1234`.

- **UAVFF3D-Real** combines real UAV image blocks with reconstruction supervision and LiDAR-supported test scenes. Reference LiDAR geometry is aligned with the SfM coordinate system and rendered into image-aligned depth maps.
- **UAVFF3D-Syn** provides synthetic UAV views rendered from textured 3D assets, with diverse flight heights, hFOVs, nadir/oblique views, and irregular trajectories. The large and local subsets are stored as `UAVFF3D-Syn-L/` and `UAVFF3D-Syn-S/`.
- **UAVFF3D-FA** varies hFOV and flight height while maintaining approximately comparable image footprints. It is an evaluation-only diagnostic split.

UseGeo and UrbanScene3D are external evaluation datasets; prepare their WAI scenes separately.

Set `DATA_ROOT` to a directory containing:

| Evaluation name | Directory | Config/loader identifier |
| --- | --- | --- |
| `uavff3d_real` | `UAVFF3D-Real` | `a3dreal_wai` / `A3DRealWAI` |
| `uavff3d_fa` | `UAVFF3D-FA` | `a3dsynl_fa_wai` / `A3DSynLargeFAWAI` |
| `usegeo` | `usegeo` | `usegeo_wai` / `UseGeoWAI` |
| `urbanscene3d` | `urbanscene3d` | `urbanscene3d_wai` / `UrbanScene3DWAI` |

Set `METADATA_ROOT` to the supplied dataset metadata root (default: `$DATA_ROOT/metadata`). Keep the supplied test splits and covisibility metadata to reproduce sampling. Dataset directory names can be overridden, for example:

```bash
python scripts/evaluate.py --methods vggt --dataset usegeo --views 8 \
  --override dataset.usegeo_wai.test.ROOT=/absolute/path/to/usegeo
```

The paper configuration `benchmark_518_a3d_enrich_usegeo_us3d` selects 120 UrbanScene3D, 60 UseGeo, 270 UAVFF3D-Real, and 160 UAVFF3D-FA multi-view sets. ENRICH is not part of its active test expression. Resolution and aspect-ratio options are dataset-specific; use the supplied configurations for comparable evaluation.



## Scene format

```text
scene/
  images/000000.png
  cams/000000.txt
  depth/000000.exr
  mask/000000.png        # optional
  scene_meta.json
```

Image, camera, and depth stems must match. BlendedMVS-style camera text files contain an `extrinsic` 4×4 world-to-camera matrix, an `intrinsic` 3×3 calibration matrix, and `h w hfov` image dimensions and horizontal field-of-view information. Scene metadata stores the inverse camera-to-world transform in OpenCV coordinates: x right, y down, z forward.

Use the released metadata and test splits for comparable evaluation. Split files include `metadata/train/UAVFF3D-Real_scene_list_train.npy`, the corresponding `.txt`, and `UAVFF3D-Real_scene_hfov_train.json`, with equivalent validation/test files where applicable. Covisibility metadata supports the multi-view random-walk sampler.

The in-repository [data processing tools](../data_processing/README.md) provide WAI conversion, depth reprojection/covisibility processing, metadata aggregation, and visualization utilities.

## Dataset license

The released UAVFF3D-Real training and test splits and the derived UAVFF3D-Syn benchmark data use [CC BY-NC 4.0](../LICENSE-DATA.md). Provide attribution, link to the license, and identify modifications when sharing or adapting the data for noncommercial use. This covers the distributed RGB images, cameras, depth maps, validity masks, and annotations.

Original full-resolution UAV imagery, raw LiDAR point clouds, source meshes, and textures are not redistributed. Original asset licenses and purchase terms remain applicable. External datasets and model weights retain their own release terms.
