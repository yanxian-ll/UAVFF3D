#!/bin/bash

# Shared evaluation-repeat settings for the UAVFF3D paper scripts.
# The model/inference seed remains controlled by each original script; this
# seed controls only the random-walk construction of evaluation view groups.
EVAL_REPEAT_ID="${EVAL_REPEAT_ID:-0}"
EVAL_SAMPLING_SEED="${EVAL_SAMPLING_SEED:-777}"
EVAL_RUN_SUFFIX="/repeat_${EVAL_REPEAT_ID}_seed${EVAL_SAMPLING_SEED}"

EVAL_DATASET_SEED_OVERRIDES=(
    "dataset.urbanscene3d_wai.test.seed=${EVAL_SAMPLING_SEED}"
    "dataset.usegeo_wai.test.seed=${EVAL_SAMPLING_SEED}"
    "dataset.a3dreal_wai.test.seed=${EVAL_SAMPLING_SEED}"
    "dataset.a3dsynl_fa_wai.test.seed=${EVAL_SAMPLING_SEED}"
    "dataset.enrich_wai.test.seed=${EVAL_SAMPLING_SEED}"
)

echo "UAVFF3D evaluation repeat=${EVAL_REPEAT_ID}, sampling_seed=${EVAL_SAMPLING_SEED}"
