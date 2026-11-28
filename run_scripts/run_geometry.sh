#!/usr/bin/env bash
# Pretrained BERT geometry on the train split, before finetuning.
#   bash run_scripts/run_geometry.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env.sh"
cd "${NLP_ROOT}"

exec "${NLP_PYTHON}" -m eval.pretrained_geometry \
  --data-config configs/data.json \
  --output-dir "${NLP_OUTPUT_ROOT}/geometry"
