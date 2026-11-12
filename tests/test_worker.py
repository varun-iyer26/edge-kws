"""Queue mechanics of scripts/worker.py, run locally with the CPU probe item."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import worker  # noqa: E402


def _run_worker(tmp_path: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "worker.py"),
         "--queue", str(tmp_path / "queue"), "--runs-dir", str(tmp_path / "runs"),
         "--log-dir", str(tmp_path / "logs"), "--exit-when-empty"],
        capture_output=True, text=True, timeout=120,
    )


def test_probe_and_bad_item_drain(tmp_path):
    pending = tmp_path / "queue" / "pending"
    pending.mkdir(parents=True)
    (pending / "000_cuda_probe.json").write_text(json.dumps({"kind": "probe", "group": "probe"}))
    (pending / "001_bad.json").write_text(json.dumps({"kind": "nonsense"}))
    res = _run_worker(tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    q = tmp_path / "queue"
    assert (q / "done" / "000_cuda_probe.json").exists()
    assert (q / "failed" / "001_bad.json").exists()
    assert (q / "failed" / "001_bad.err.txt").exists()
    assert not list((q / "running").glob("*.json"))
    records = list((tmp_path / "runs" / "probe").glob("cuda_probe_*/record.json"))
    assert len(records) == 1
    rec = json.loads(records[0].read_text())
    assert "cuda_available" in rec and "torch_version" in rec


def test_claim_order_and_own_resume(tmp_path):
    q = tmp_path / "queue"
    for sub in worker.SUBDIRS:
        (q / sub).mkdir(parents=True)
    (q / "pending" / "200_b.json").write_text("{}")
    (q / "pending" / "100_a.json").write_text("{}")
    (q / "running" / "777__050_resume.json").write_text("{}")
    # The item owned by this job id comes first, then pending in name order.
    assert worker.claim(q, "777").name == "777__050_resume.json"
    (q / "running" / "777__050_resume.json").rename(q / "done" / "050_resume.json")
    assert worker.claim(q, "777").name == "777__100_a.json"
    assert (q / "pending" / "200_b.json").exists()


def test_item_waits_for_required_files(tmp_path):
    q = tmp_path / "queue"
    for sub in worker.SUBDIRS:
        (q / sub).mkdir(parents=True)
    gate = tmp_path / "cache_meta.json"
    (q / "pending" / "100_gated.json").write_text(json.dumps({"requires": [str(gate)]}))
    (q / "pending" / "200_free.json").write_text("{}")
    assert worker.claim(q, "1").name == "1__200_free.json"
    (q / "running" / "1__200_free.json").rename(q / "done" / "200_free.json")
    assert worker.claim(q, "1") is None
    gate.write_text("{}")
    assert worker.claim(q, "1").name == "1__100_gated.json"


def test_gpu_item_is_left_for_gpu_workers(tmp_path, monkeypatch):
    q = tmp_path / "queue"
    for sub in worker.SUBDIRS:
        (q / sub).mkdir(parents=True)
    (q / "pending" / "000_probe.json").write_text(json.dumps({"needs_gpu": True}))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert worker.claim(q, "cpu1") is None
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert worker.claim(q, "gpu1").name == "gpu1__000_probe.json"
