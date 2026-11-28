#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m data.analyze --data-config configs/data.json --output-dir outputs/analysis
