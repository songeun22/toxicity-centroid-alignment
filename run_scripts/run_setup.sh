#!/usr/bin/env bash
# Project venv:
#   bash run_scripts/run_setup.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env.sh"
cd "${NLP_ROOT}"

python3 -m venv "${NLP_ROOT}/.venv"
"${NLP_ROOT}/.venv/bin/pip" install -r "${NLP_ROOT}/requirements.txt"
