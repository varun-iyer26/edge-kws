#!/usr/bin/env python
"""Record whether this node's GPU works with the installed torch build.

Logs torch.cuda.is_available, the device name and compute capability, and the
result of a bfloat16 matrix multiply checked against float32. Writes one JSON
record to --out and prints it. Exits 0 even when CUDA is absent, so the record
itself carries the finding; exits 1 only if the record cannot be written.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import socket
import time
from pathlib import Path

import torch


def probe() -> dict:
    rec: dict = {
        "kind": "cuda_probe",
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if not rec["cuda_available"]:
        return rec
    dev = torch.device("cuda:0")
    rec["device_count"] = torch.cuda.device_count()
    rec["device_name"] = torch.cuda.get_device_name(dev)
    rec["capability"] = list(torch.cuda.get_device_capability(dev))
    rec["bf16_supported"] = torch.cuda.is_bf16_supported()
    try:
        g = torch.Generator(device=dev).manual_seed(0)
        a = torch.randn(1024, 1024, device=dev, generator=g)
        b = torch.randn(1024, 1024, device=dev, generator=g)
        ref = a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = (a.bfloat16() @ b.bfloat16()).float()
        torch.cuda.synchronize()
        rel = ((out - ref).norm() / ref.norm()).item()
        rec["bf16_matmul"] = {
            "ok": bool(torch.isfinite(out).all().item()) and rel < 2e-2,
            "shape": [1024, 1024],
            "rel_error_vs_fp32": rel,
            "time_ms": (time.perf_counter() - t0) * 1e3,
        }
    except Exception as exc:  # the record should carry any failure
        rec["bf16_matmul"] = {"ok": False, "error": repr(exc)}
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rec = probe()
    text = json.dumps(rec, indent=1)
    print(text, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
