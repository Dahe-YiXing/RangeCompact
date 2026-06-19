#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RUN_TYPE="smoke"
export EPOCHS="1"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export MAX_TRAIN_SAMPLES="2"
export MAX_VAL_SAMPLES="2"
export MAX_TEST_SAMPLES="4"
export MAX_TRAIN_BATCHES="1"
export MAX_VAL_BATCHES="1"
export MAX_TEST_BATCHES="1"

MODE=decoder_check bash "${SCRIPT_DIR}/run_one_experiment.sh"
MODE=tiny_overfit MAX_TEST_SAMPLES=2 bash "${SCRIPT_DIR}/run_one_experiment.sh"
