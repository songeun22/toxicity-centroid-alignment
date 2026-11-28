#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

GROUP="${1:-religion}"

python -m train.ours_trainer \
  --data-config configs/data.json \
  --config configs/ours.json \
  --group "$GROUP"
