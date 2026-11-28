#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

GROUP="${1:-religion}"

python -m train.cl_trainer \
  --data-config configs/data.json \
  --config configs/cl.json \
  --loss contrastive \
  --group "$GROUP"
