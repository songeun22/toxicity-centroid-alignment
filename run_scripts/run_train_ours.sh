#!/usr/bin/env bash
# Subgroup-distance loss. One process per family, in order.
#   bash run_scripts/run_train_ours.sh
set -euo pipefail

FAMILIES=(gender race religion)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env.sh"
cd "${NLP_ROOT}"

for FAMILY in "${FAMILIES[@]}"; do
  "${NLP_PYTHON}" -m train.ours_trainer \
    --data-config configs/data.json \
    --config configs/ours.json \
    --group "${FAMILY}"
done
