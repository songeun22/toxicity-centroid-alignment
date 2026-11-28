#!/usr/bin/env bash
# Identity base rates. No model and no GPU.
#   bash run_scripts/run_analyze.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env.sh"
cd "${NLP_ROOT}"

exec "${NLP_PYTHON}" -m data.analyze \
  --data-config configs/data.json \
  --output-dir "${NLP_OUTPUT_ROOT}/analysis"
