"""Run records: one JSON file per training run, validated against results/schema.json."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import jsonschema

from kws.utils import repo_root

SCHEMA_PATH = repo_root() / "results" / "schema.json"


def load_schema(path: str | Path = SCHEMA_PATH) -> dict:
    return json.loads(Path(path).read_text())


def validate_record(record: dict, schema: dict | None = None) -> None:
    """Raise ``jsonschema.ValidationError`` when the record does not match the schema."""
    jsonschema.validate(record, schema or load_schema())


def write_record(record: dict, path: str | Path, validate: bool = True) -> None:
    if validate:
        validate_record(record)
    path = Path(path)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=False) + "\n")
    tmp.replace(path)


def read_record(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def gpu_info() -> dict:
    """Device name, compute capability, driver and CUDA runtime versions, as available."""
    import torch

    info = {
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "name": None,
        "compute_capability": None,
        "driver_version": None,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["name"] = p.name
        info["compute_capability"] = f"{p.major}.{p.minor}"
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            info["driver_version"] = out.stdout.strip().splitlines()[0]
        except (subprocess.SubprocessError, FileNotFoundError, OSError, IndexError):
            info["driver_version"] = None
    return info
