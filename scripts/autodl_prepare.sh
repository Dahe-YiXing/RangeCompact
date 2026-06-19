#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/datasets/thz_v02}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/root/autodl-tmp/outputs/rangecompact}"
DATASET="thz_nf_hybrid_balanced_seed42_v0.2"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

cd "${REPO_ROOT}"
if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: remote worktree is dirty." >&2
  git status --short >&2
  exit 1
fi
git fetch origin
git pull --ff-only origin main

for file in train.npz val.npz test.npz config.json; do
  if [[ ! -f "${DATA_ROOT}/${DATASET}/${file}" ]]; then
    echo "ERROR: missing dataset file: ${DATA_ROOT}/${DATASET}/${file}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_ROOT}/runs" "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/summaries" "${OUTPUT_ROOT}/checkpoints"
PREPARE_DIR="${OUTPUT_ROOT}/summaries/prepare_${TIMESTAMP}"
mkdir -p "${PREPARE_DIR}"
git rev-parse HEAD | tee "${PREPARE_DIR}/git_commit.txt"

"${PYTHON}" - <<PY
import json, platform, subprocess, sys
from pathlib import Path
import numpy, torch
env = {
  "python": sys.executable,
  "python_version": sys.version,
  "platform": platform.platform(),
  "torch_version": torch.__version__,
  "torch_cuda": torch.version.cuda,
  "cuda_available": torch.cuda.is_available(),
  "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
  "numpy_version": numpy.__version__,
  "nvidia_smi": subprocess.getoutput("nvidia-smi"),
  "data_root": "${DATA_ROOT}",
  "output_root": "${OUTPUT_ROOT}",
}
Path("${PREPARE_DIR}/env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
print(json.dumps(env, indent=2))
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is not available")
PY

"${PYTHON}" -m compileall -q main.py dataloader models physics utils tests summarize_results.py
"${PYTHON}" -m unittest discover -s tests -v
echo "Prepare OK: ${PREPARE_DIR}"
