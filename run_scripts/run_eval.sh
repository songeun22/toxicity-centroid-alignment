#!/usr/bin/env bash
# Test-split eval for one family.
#   bash run_scripts/run_eval.sh
set -euo pipefail

GROUP=religion

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env.sh"
cd "${NLP_ROOT}"

exec "${NLP_PYTHON}" -m eval.evaluate \
  --data-config configs/data.json \
  --group "${GROUP}" \
  --output-dir "${NLP_OUTPUT_ROOT}/eval/${GROUP}" \
  --checkpoint "baseline=${NLP_OUTPUT_ROOT}/baseline/best" \
  --checkpoint "cl=${NLP_OUTPUT_ROOT}/cl/${GROUP}/best" \
  --checkpoint "ours=${NLP_OUTPUT_ROOT}/ours/${GROUP}/best" \
  --embeddings
