#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m train.cl_trainer \
  --data-config configs/data.json \
  --config configs/cl.json \
  --loss ce \
  --output-dir outputs/baseline
