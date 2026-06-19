import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(force_cpu=False):
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_git_commit(repo_dir):
    repo_dir = Path(repo_dir).resolve()
    try:
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={repo_dir.as_posix()}", "rev-parse", "HEAD"],
            cwd=repo_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def collect_environment():
    cuda_available = torch.cuda.is_available()
    return {
        "python": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": cuda_available,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "numpy_version": np.__version__,
        "pid": os.getpid(),
    }


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
