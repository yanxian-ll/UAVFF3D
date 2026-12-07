#!/bin/bash
set -euo pipefail

# Run every MapAnything configuration reported in the UAVFF3D paper, using
# only the 8-view benchmark. The four repeated-sampling configurations retain
# the five-repeat/seed behavior defined by run_paper_repeats.sh.
#
# Usage:
#   bash bash_scripts/benchmark/uav_dense_n_view/run_mapanything_8_view.sh [CUDA_DEVICE]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_DEVICE="${1:-0}"

MAPANYTHING_METHODS=(
    mapa
    mapa_c
    mapa_p
    mapa_cp
    mapa_ft
    mapa_ft_public
    mapa_ft_c
    mapa_ft_p
    mapa_ft_cp
    mapa_ft_a3dreal
    mapa_ft_a3dsyn
)

echo "Running all MapAnything paper methods with view=8 on CUDA device ${CUDA_DEVICE}"
EVAL_NUM_VIEWS_ONLY=8 \
    bash "${ROOT_DIR}/run_paper_repeats.sh" "${MAPANYTHING_METHODS[@]}" "${CUDA_DEVICE}"
