#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "Paper models Pi3, Pi3X and VGGT are vendored in mapanything/models/external/."
echo "For DA3, install the optional dependency from the official repository:"
echo "  python -m pip install '$ROOT_DIR[da3]'"
echo "See docs/EVALUATION.md and docs/DATA.md for model and data setup."
