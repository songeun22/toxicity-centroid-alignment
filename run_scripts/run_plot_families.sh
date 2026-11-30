#!/usr/bin/env bash
# Methods side by side across families, from eval/<family>/*.json.
# Run after run_eval.sh has finished for every family. No GPU:
#   bash run_scripts/run_plot_families.sh
set -euo pipefail

FAMILIES=(gender religion race)
METHODS=(baseline cl ours)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env.sh"
cd "${NLP_ROOT}"

exec "${NLP_PYTHON}" -m eval.plot_families \
  --families "${FAMILIES[@]}" \
  --methods "${METHODS[@]}"
