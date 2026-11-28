# Local paths. Source this from a run_scripts entrypoint:
#   source "$(cd "$(dirname "$0")/.." && pwd)/env.sh"
#
# Checkpoints and figures go under the checkout. Wandb stays offline
# unless WANDB_MODE is changed. The Hugging Face cache is the default
# for this machine.

NLP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NLP_ROOT

export NLP_OUTPUT_ROOT="${NLP_OUTPUT_ROOT:-${NLP_ROOT}/outputs}"
export NLP_PYTHON="${NLP_PYTHON:-${NLP_ROOT}/.venv/bin/python}"
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT="${WANDB_PROJECT:-toxicity-bias}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-${NLP_OUTPUT_ROOT}/wandb}"

mkdir -p "$NLP_OUTPUT_ROOT" "$WANDB_DIR"
