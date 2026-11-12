#!/usr/bin/env python
"""Long-lived GPU worker that drains a directory work queue.

Queue layout under ``--queue`` (default ``$KWS_ROOT/queue``)::

    pending/   config JSONs waiting to run; claimed in sorted file-name order,
               so a numeric prefix (``000_``, ``100_``) sets the priority
    running/   claimed items, renamed ``<owner>__<name>.json`` where the owner
               is the SLURM job id (or ``local-<pid>`` off the cluster)
    done/      items whose child process exited 0
    failed/    items whose child exited non-zero, with ``<name>.err.txt``
    STOP       if present, workers finish the current item and exit

Claiming is an atomic ``os.rename`` from ``pending/`` to ``running/``, so two
workers never take the same item. On start, a worker first resumes items in
``running/`` that carry its own job id (a requeued SLURM job keeps its id), then
reclaims items whose owner job is no longer in ``squeue``, then takes new work.
Training resumes from the run's per-epoch checkpoint, so a preemption costs at
most one epoch.

When the job's walltime is within ``--margin-min`` minutes, the worker stops
the child, returns the item to ``pending/`` under its original name, and exits.
On SIGTERM (preemption or scancel) it stops the child and leaves the item in
``running/`` for the requeued job or a later worker to resume.

Item format (JSON)::

    {"kind": "train", "group": "baseline", "seed": 0,
     "config": "baseline"            # named config, or
     "config_json": {...},           # an inline config dict
     "epochs": 3, "max_train_clips": 512}   # optional overrides
    {"kind": "probe", "group": "probe"}      # scripts/cuda_probe.py
    {"kind": "quant", "run": "baseline/baseline_s0",
     "args": ["--qat-epochs", "2"]}          # scripts/quantize.py on a finished run

Any item may carry ``"requires": [paths]`` (environment variables expanded);
it stays in ``pending/`` until every path exists, and later items may run first.
An item with ``"needs_gpu": true`` is claimed only by a worker that SLURM gave a
GPU (``CUDA_VISIBLE_DEVICES`` set).

Run records go to ``$KWS_RUNS_DIR/<group>/...``; ``scripts/pull_results.sh``
copies them into ``results/runs/`` on the laptop.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUBDIRS = ("pending", "running", "done", "failed")


def log(msg: str) -> None:
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def owner_id() -> str:
    return os.environ.get("SLURM_JOB_ID") or f"local-{os.getpid()}"


def job_end_time() -> float | None:
    """Unix time at which SLURM will end this job, or None off the cluster.

    ``squeue``'s end time comes first. On klone, ``SLURM_JOB_END_TIME`` was
    measured at start time plus 60 seconds for a 30-minute job (2026-11-11), so
    the variable is used only when ``squeue`` gives no answer.
    """
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", job, "-o", "%e"], capture_output=True, text=True, timeout=30
        ).stdout.strip()
        return dt.datetime.fromisoformat(out).timestamp()
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    end = os.environ.get("SLURM_JOB_END_TIME")
    return float(end) if end and end.isdigit() else None


def live_jobs() -> set[str] | None:
    """Job ids of this user's queued or running jobs; None if squeue is unavailable."""
    try:
        res = subprocess.run(
            ["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%A"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return {line.strip() for line in res.stdout.splitlines() if line.strip()}


def split_owner(path: Path) -> tuple[str, str]:
    owner, _, name = path.name.partition("__")
    return owner, name


def ready(path: Path) -> bool:
    """False while any file in the item's ``requires`` list is missing.

    An unreadable item counts as ready so that it is claimed and moved to failed/.
    """
    try:
        item = json.loads(path.read_text())
    except (OSError, ValueError):
        return True
    if not isinstance(item, dict):
        return True
    if item.get("needs_gpu") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        return False  # left for a GPU worker
    return all(Path(os.path.expandvars(r)).exists() for r in item.get("requires", []))


def claim(queue: Path, me: str) -> Path | None:
    """Return a running/ item this worker now owns, or None if there is no work."""
    running = queue / "running"
    mine = sorted(p for p in running.glob("*.json") if split_owner(p)[0] == me)
    if mine:
        log(f"resuming own item {mine[0].name}")
        return mine[0]
    alive = live_jobs()
    if alive is not None:
        for p in sorted(running.glob("*.json")):
            owner, name = split_owner(p)
            if owner.isdigit() and owner not in alive:
                dest = running / f"{me}__{name}"
                try:
                    os.rename(p, dest)
                except FileNotFoundError:
                    continue
                log(f"reclaimed {name} from finished job {owner}")
                return dest
    for p in sorted((queue / "pending").glob("*.json")):
        if not ready(p):
            continue
        dest = running / f"{me}__{p.name}"
        try:
            os.rename(p, dest)
        except FileNotFoundError:
            continue  # another worker took it first
        log(f"claimed {p.name}")
        return dest
    return None


def build_command(item: dict, item_path: Path, args) -> list[str]:
    kind = item.get("kind", "train")
    group = item.get("group", kind)
    py = sys.executable
    if kind == "probe":
        out = Path(args.runs_dir) / group / f"cuda_probe_{owner_id()}" / "record.json"
        return [py, str(HERE / "cuda_probe.py"), "--out", str(out)]
    if kind == "quant":
        run_dir = Path(args.runs_dir) / item["run"]
        return [py, str(HERE / "quantize.py"), "--run-dir", str(run_dir),
                "--cache", args.cache, *[str(a) for a in item.get("args", [])]]
    if kind != "train":
        raise ValueError(f"unknown item kind {kind!r}")
    cmd = [
        py, str(HERE / "train.py"),
        "--seed", str(item["seed"]), "--group", group,
        "--runs-dir", args.runs_dir, "--cache", args.cache,
        "--data-root", args.data_root, "--splits-summary", args.splits_summary,
    ]
    if "config_json" in item:
        cfg_path = item_path.parent / f".{split_owner(item_path)[1]}.config"
        cfg_path.write_text(json.dumps(item["config_json"]))
        cmd += ["--config-json", str(cfg_path)]
    else:
        cmd += ["--config", item.get("config", "baseline")]
    if item.get("epochs") is not None:
        cmd += ["--epochs", str(item["epochs"])]
    if item.get("max_train_clips") is not None:
        cmd += ["--max-train-clips", str(item["max_train_clips"])]
    return cmd


class Worker:
    def __init__(self, args):
        self.args = args
        self.queue = Path(args.queue)
        for sub in SUBDIRS:
            (self.queue / sub).mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(args.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.me = owner_id()
        self.end = job_end_time()
        self.end_checked = time.time()
        self.terminated = False
        self.child: subprocess.Popen | None = None
        signal.signal(signal.SIGTERM, self._on_term)

    def _on_term(self, signum, frame) -> None:
        log("SIGTERM received; stopping child and leaving the item in running/")
        self.terminated = True
        self._stop_child()

    def _stop_child(self) -> None:
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.child.kill()

    def time_left(self) -> float:
        if time.time() - self.end_checked > 300:  # the end time can move (requeue, extension)
            self.end = job_end_time() or self.end
            self.end_checked = time.time()
        return float("inf") if self.end is None else self.end - time.time()

    def near_walltime(self) -> bool:
        return self.time_left() < self.args.margin_min * 60

    def stop_requested(self) -> bool:
        return (self.queue / "STOP").exists()

    def run_item(self, path: Path) -> str:
        """Run one claimed item; returns done, failed, returned, or terminated."""
        name = split_owner(path)[1]
        try:
            item = json.loads(path.read_text())
            cmd = build_command(item, path, self.args)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._finish(path, "failed", f"bad item: {exc!r}\n")
            return "failed"
        item_log = self.log_dir / f"{Path(name).stem}.log"
        log(f"running {name}: {' '.join(cmd)} (log {item_log})")
        with open(item_log, "a") as fh:
            fh.write(f"\n=== {dt.datetime.now().isoformat()} owner {self.me} "
                     f"host {os.uname().nodename} ===\n")
            fh.flush()
            self.child = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
            while self.child.poll() is None:
                if self.terminated:
                    break
                if self.near_walltime():
                    log(f"walltime nearly up ({self.time_left() / 60:.1f} min left); "
                        f"returning {name} to pending/")
                    self._stop_child()
                    os.rename(path, self.queue / "pending" / name)
                    return "returned"
                time.sleep(5)
            code = self.child.wait()
        self.child = None
        if self.terminated:
            return "terminated"
        if code == 0:
            self._finish(path, "done")
            log(f"{name} done")
            return "done"
        tail = item_log.read_text().splitlines()[-40:]
        self._finish(path, "failed", f"exit code {code}\n" + "\n".join(tail) + "\n")
        log(f"{name} failed with exit code {code}")
        return "failed"

    def _finish(self, path: Path, dest: str, err: str | None = None) -> None:
        name = split_owner(path)[1]
        target = self.queue / dest / name
        if target.exists():
            target = target.with_name(f"{target.stem}.{int(time.time())}.json")
        os.rename(path, target)
        if err is not None:
            target.with_suffix(".err.txt").write_text(err)

    def loop(self) -> int:
        left = "unknown" if self.end is None else f"{self.time_left() / 60:.0f} min"
        log(f"worker {self.me} on {os.uname().nodename}; queue {self.queue}; walltime left {left}")
        while not self.terminated:
            if self.stop_requested():
                log("STOP file present; exiting")
                return 0
            if self.near_walltime():
                log("walltime nearly up; exiting")
                return 0
            path = claim(self.queue, self.me)
            if path is None:
                if self.args.exit_when_empty:
                    log("queue empty; exiting")
                    return 0
                time.sleep(self.args.idle_s)
                continue
            status = self.run_item(path)
            if status in ("returned", "terminated"):
                return 0
        return 0


def parse(argv=None):
    root = os.environ.get("KWS_ROOT", str(HERE.parent))
    runs = os.environ.get("KWS_RUNS_DIR", str(Path(root) / "runs"))
    data = os.environ.get("KWS_DATA_DIR", str(Path(root) / "data"))
    cache = os.environ.get("KWS_CACHE_DIR", str(Path(root) / "cache"))
    logs = os.environ.get("KWS_LOG_DIR", str(Path(root) / "logs"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--queue", default=str(Path(root) / "queue"))
    ap.add_argument("--runs-dir", default=runs)
    ap.add_argument("--cache", default=str(Path(cache) / "logmel40"))
    ap.add_argument("--data-root", default=str(Path(data) / "speech_commands_v0.02"))
    ap.add_argument("--splits-summary", default=str(Path(runs) / "data" / "splits_summary.json"))
    ap.add_argument("--log-dir", default=str(Path(logs) / "queue"))
    ap.add_argument("--idle-s", type=float, default=10.0, help="sleep between polls when idle")
    ap.add_argument("--margin-min", type=float, default=8.0,
                    help="return work and exit when this many minutes of walltime remain")
    ap.add_argument("--exit-when-empty", action="store_true", help="for tests and local runs")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.exit(Worker(parse()).loop())
