#!/usr/bin/env bash
# Contrastive loss. One process per family, in order.
#   bash run_scripts/run_train_cl.sh
set -euo pipefail

FAMILIES=(gender race religion)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env.sh"
cd "${NLP_ROOT}"

for FAMILY in "${FAMILIES[@]}"; do
  "${NLP_PYTHON}" -m train.cl_trainer \
    --data-config configs/data.json \
    --config configs/cl.json \
    --loss contrastive \
    --group "${FAMILY}"
done
