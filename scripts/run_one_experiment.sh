#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/datasets/thz_v02}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/root/autodl-tmp/outputs/rangecompact}"
SCENARIO="${SCENARIO:-hybrid_balanced}"
MODE="${MODE:-train}"
RUN_TYPE="${RUN_TYPE:-formal}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-16}"
WORKERS="${WORKERS:-4}"
LR="${LR:-1e-4}"
LAMBDA_H="${LAMBDA_H:-1.0}"
PRINT_FREQ="${PRINT_FREQ:-20}"

MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-}"
MAX_VAL_BATCHES="${MAX_VAL_BATCHES:-}"
MAX_TEST_BATCHES="${MAX_TEST_BATCHES:-}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}"
MAX_VAL_SAMPLES="${MAX_VAL_SAMPLES:-}"
MAX_TEST_SAMPLES="${MAX_TEST_SAMPLES:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: remote worktree is dirty." >&2
  git status --short >&2
  exit 1
fi
git fetch origin
LOCAL_COMMIT="$(git rev-parse HEAD)"
REMOTE_COMMIT="$(git rev-parse origin/main)"
if [[ "${LOCAL_COMMIT}" != "${REMOTE_COMMIT}" ]]; then
  echo "ERROR: local HEAD does not match origin/main. Run autodl_prepare first." >&2
  exit 1
fi

SHORT_COMMIT="$(git rev-parse --short HEAD)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ID="${TIMESTAMP}_${MODE}_${SCENARIO}_${SHORT_COMMIT}"
RUN_DIR="${OUTPUT_ROOT}/runs/${RUN_ID}"
CHECKPOINT_DIR="${OUTPUT_ROOT}/checkpoints/${RUN_ID}"
LOG_PATH="${OUTPUT_ROOT}/logs/${RUN_ID}.log"
mkdir -p "${RUN_DIR}" "${CHECKPOINT_DIR}" "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/summaries"

cmd=(
  "${PYTHON}" main.py
  --mode "${MODE}"
  --data-root "${DATA_ROOT}"
  --scenario "${SCENARIO}"
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --workers "${WORKERS}"
  --lr "${LR}"
  --lambda-h "${LAMBDA_H}"
  --print-freq "${PRINT_FREQ}"
  --run-dir "${RUN_DIR}"
  --checkpoint-dir "${CHECKPOINT_DIR}"
)
[[ -n "${MAX_TRAIN_BATCHES}" ]] && cmd+=(--max-train-batches "${MAX_TRAIN_BATCHES}")
[[ -n "${MAX_VAL_BATCHES}" ]] && cmd+=(--max-val-batches "${MAX_VAL_BATCHES}")
[[ -n "${MAX_TEST_BATCHES}" ]] && cmd+=(--max-test-batches "${MAX_TEST_BATCHES}")
[[ -n "${MAX_TRAIN_SAMPLES}" ]] && cmd+=(--max-train-samples "${MAX_TRAIN_SAMPLES}")
[[ -n "${MAX_VAL_SAMPLES}" ]] && cmd+=(--max-val-samples "${MAX_VAL_SAMPLES}")
[[ -n "${MAX_TEST_SAMPLES}" ]] && cmd+=(--max-test-samples "${MAX_TEST_SAMPLES}")

printf "%q " "${cmd[@]}" > "${RUN_DIR}/command.txt"
printf "\n" >> "${RUN_DIR}/command.txt"
printf "%s\n" "${LOCAL_COMMIT}" > "${RUN_DIR}/git_commit.txt"
"${PYTHON}" - <<PY
import json
from pathlib import Path
payload = {
  "run_id": "${RUN_ID}",
  "run_type": "${RUN_TYPE}",
  "mode": "${MODE}",
  "scenario": "${SCENARIO}",
  "git_commit": "${LOCAL_COMMIT}",
}
Path("${RUN_DIR}/config_shell.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY

echo "RUN_ID=${RUN_ID}"
set +e
"${cmd[@]}" 2>&1 | tee "${LOG_PATH}"
status="${PIPESTATUS[0]}"
set -e
if [[ "${status}" != "0" ]]; then
  echo "ERROR: run failed. See ${LOG_PATH}" >&2
  exit "${status}"
fi
"${PYTHON}" summarize_results.py --runs-dir "${OUTPUT_ROOT}/runs" --output-dir "${OUTPUT_ROOT}/summaries"
echo "Run OK: ${RUN_DIR}"
