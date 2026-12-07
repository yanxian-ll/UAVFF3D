#!/bin/bash
set -euo pipefail

# Run only methods/variants reported in the UAVFF3D paper and revision.
# Usage:
#   bash .../run_paper_repeats.sh METHOD... [CUDA_DEVICE]
#   bash .../run_paper_repeats.sh all 0
# Example:
#   bash .../run_paper_repeats.sh mapa_ft_cp 0
#   bash .../run_paper_repeats.sh vggt vggt_ft 0

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAMPLING_SEEDS=(777 778 779 780 781)

declare -A PAPER_SCRIPTS=(
    [vggt]="vggt/vggt.sh"
    [vggt_ft]="vggt/vggt_ft.sh"
    [pi3]="pi3/pi3.sh"
    [pi3_ft]="pi3/pi3_ft.sh"
    [pi3_ft_public]="pi3/pi3_ft_public.sh"
    [pi3_ft_a3dreal]="pi3/pi3_ft_a3dreal.sh"
    [pi3_ft_a3dsyn]="pi3/pi3_ft_a3dsyn.sh"
    [mapa]="mapa/mapa.sh"
    [mapa_c]="mapa/mapa_c.sh"
    [mapa_p]="mapa/mapa_p.sh"
    [mapa_cp]="mapa/mapa_cp.sh"
    [mapa_ft]="mapa/mapa_ft.sh"
    [mapa_ft_public]="mapa/mapa_ft_public.sh"
    [mapa_ft_c]="mapa/mapa_ft_c.sh"
    [mapa_ft_p]="mapa/mapa_ft_p.sh"
    [mapa_ft_cp]="mapa/mapa_ft_cp.sh"
    [mapa_ft_a3dreal]="mapa/mapa_ft_a3dreal.sh"
    [mapa_ft_a3dsyn]="mapa/mapa_ft_a3dsyn.sh"
    [pi3x]="pi3x/pi3x.sh"
    [pi3x_c]="pi3x/pi3x_c.sh"
    [pi3x_p]="pi3x/pi3x_p.sh"
    [pi3x_cp]="pi3x/pi3x_cp.sh"
    [pi3x_ft]="pi3x/pi3x_ft.sh"
    [pi3x_ft_c]="pi3x/pi3x_ft_c.sh"
    [pi3x_ft_p]="pi3x/pi3x_ft_p.sh"
    [pi3x_ft_cp]="pi3x/pi3x_ft_cp.sh"
    [da3]="da3/da3.sh"
    [da3_cp]="da3/da3_cp.sh"
)

# Only these four configurations are used by the repeated-sampling appendix.
declare -A REPEATED_METHODS=(
    [mapa_ft]=1
    [mapa_ft_c]=1
    [mapa_ft_p]=1
    [mapa_ft_cp]=1
)

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 METHOD... [CUDA_DEVICE]" >&2
    echo "Methods: all ${!PAPER_SCRIPTS[*]}" >&2
    exit 2
fi

ARGS=("$@")
CUDA_DEVICE=0
last_idx=$((${#ARGS[@]} - 1))
if [[ "${ARGS[${last_idx}]}" =~ ^[0-9]+$ ]]; then
    CUDA_DEVICE="${ARGS[${last_idx}]}"
    unset 'ARGS[last_idx]'
fi

if [[ ${#ARGS[@]} -eq 0 ]]; then
    echo "At least one method is required before CUDA_DEVICE." >&2
    exit 2
fi

if [[ " ${ARGS[*]} " == *" all "* && ${#ARGS[@]} -ne 1 ]]; then
    echo "Method 'all' cannot be combined with explicit method names." >&2
    exit 2
fi

if [[ "${ARGS[0]}" == "all" ]]; then
    mapfile -t METHODS < <(printf '%s\n' "${!PAPER_SCRIPTS[@]}" | sort)
else
    METHODS=()
    for method_name in "${ARGS[@]}"; do
        if [[ -z "${PAPER_SCRIPTS[${method_name}]:-}" ]]; then
            echo "Unknown paper method: ${method_name}" >&2
            echo "Methods: all ${!PAPER_SCRIPTS[*]}" >&2
            exit 2
        fi
        METHODS+=("${method_name}")
    done
fi

for method_name in "${METHODS[@]}"; do
    script_path="${ROOT_DIR}/${PAPER_SCRIPTS[${method_name}]}"
    if [[ -n "${REPEATED_METHODS[${method_name}]:-}" ]]; then
        repeat_ids=("${!SAMPLING_SEEDS[@]}")
    else
        repeat_ids=(0)
    fi
    for repeat_id in "${repeat_ids[@]}"; do
        sampling_seed="${SAMPLING_SEEDS[${repeat_id}]}"
        echo "Running ${method_name}: repeat=${repeat_id}, sampling_seed=${sampling_seed}"
        if [[ "${PAPER_REPEATS_DRY_RUN:-0}" == "1" ]]; then
            printf 'EVAL_REPEAT_ID=%q EVAL_SAMPLING_SEED=%q bash %q %q\n' \
                "${repeat_id}" "${sampling_seed}" "${script_path}" "${CUDA_DEVICE}"
            continue
        fi
        EVAL_REPEAT_ID="${repeat_id}" \
        EVAL_SAMPLING_SEED="${sampling_seed}" \
            bash "${script_path}" "${CUDA_DEVICE}"
    done
done
