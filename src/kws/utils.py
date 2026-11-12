"""Seeding, hashing, and provenance helpers shared by every script."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and torch (CPU and every CUDA device).

    ``deterministic`` turns on cuDNN determinism and turns off benchmarking so
    that two runs with the same seed see the same convolution kernels. The cost
    is a small slowdown, which is acceptable at this model size.
    """
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker its own NumPy and Python stream derived from torch's seed."""
    import torch

    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def canonical_json(obj: Any) -> str:
    """Serialize with sorted keys and no whitespace so equal configs hash equal."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(config: dict[str, Any], length: int = 12) -> str:
    """Short SHA-256 of the canonical JSON form of a config dictionary."""
    digest = hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()
    return digest[:length]


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, streamed so large archives do not load into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo_root: str | Path | None = None) -> str | None:
    """Current commit hash, or None when the code is not inside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return None
    return out.stdout.strip() or None


def slurm_context() -> dict[str, str | None]:
    """SLURM job id, array indices, and node name from the environment, when present."""
    keys = {
        "job_id": "SLURM_JOB_ID",
        "array_job_id": "SLURM_ARRAY_JOB_ID",
        "array_task_id": "SLURM_ARRAY_TASK_ID",
        "node": "SLURMD_NODENAME",
        "partition": "SLURM_JOB_PARTITION",
        "restart_count": "SLURM_RESTART_COUNT",
    }
    return {k: os.environ.get(v) for k, v in keys.items()}


def host_context() -> dict[str, str]:
    """Hostname and Python version for the run record."""
    return {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def repo_root() -> Path:
    """Repository root, found as the parent of ``src/``."""
    return Path(__file__).resolve().parents[2]
