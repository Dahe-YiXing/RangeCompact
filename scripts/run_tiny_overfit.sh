#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODE="tiny_overfit"
export RUN_TYPE="tiny_overfit"
export EPOCHS="${EPOCHS:-300}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-64}"
export MAX_VAL_SAMPLES="${MAX_VAL_SAMPLES:-2}"
export MAX_TEST_SAMPLES="${MAX_TEST_SAMPLES:-64}"

bash "${SCRIPT_DIR}/run_one_experiment.sh"
