#!/usr/bin/env bash
# Cross-entropy baseline. One process on the current machine.
#   bash run_scripts/run_train_baseline.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env.sh"
cd "${NLP_ROOT}"

exec "${NLP_PYTHON}" -m train.cl_trainer \
  --data-config configs/data.json \
  --config configs/baseline.json \
  --loss ce
