#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

GROUP="$1"
shift

python -m eval.evaluate \
  --data-config configs/data.json \
  --group "$GROUP" \
  "$@"
