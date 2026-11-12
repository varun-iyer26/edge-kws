#!/usr/bin/env python
"""Aggregate run records into one CSV per group. Idempotent: output depends only on the inputs.

Usage: aggregate.py --records results/<group> --out results/<group>.csv

Every ``record.json`` under the records directory becomes one row with the
identifying fields, the budget, the training summary, the test accuracy, and
the per-class test accuracies. Rows are sorted by name and seed, so re-running
on the same inputs produces an identical file.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from kws.data import CLASSES
from kws.records import load_schema, read_record, validate_record

COLUMNS = [
    "name",
    "seed",
    "group",
    "family",
    "width",
    "depth",
    "feature_kind",
    "crop_frames",
    "augment",
    "macs",
    "params_trainable",
    "weights_folded",
    "flash_bytes_est",
    "peak_activation_bytes_est",
    "under_mac_budget",
    "under_flash_budget",
    "under_ram_budget",
    "test_acc",
    "best_val_acc",
    "best_epoch",
    "epochs_completed",
    "epochs_target",
    "steps",
    "final_train_loss",
    "wall_time_s",
    "sessions",
    "precision",
    "gpu",
    "node",
    "job_id",
    "array_task_id",
    "restart_count",
    "git_commit",
    "config_hash",
    "record_path",
] + [f"test_acc_{c}" for c in CLASSES]


def row_from_record(rec: dict, path: Path, root: Path) -> dict:
    m, t, b = rec["config"]["model"], rec["train"], rec["budget"]
    row = {
        "name": rec["name"],
        "seed": rec["seed"],
        "group": rec["group"],
        "family": m["family"],
        "width": m["width"],
        "depth": m["depth"],
        "feature_kind": rec["config"]["feature"]["kind"],
        "crop_frames": m.get("crop_frames") or "",
        "augment": rec["config"]["augment"]["enabled"],
        "macs": b["macs"],
        "params_trainable": b["params_trainable"],
        "weights_folded": b["weights_folded"],
        "flash_bytes_est": b["flash_bytes_est"],
        "peak_activation_bytes_est": b["peak_activation_bytes_est"],
        "under_mac_budget": b["under_mac_budget"],
        "under_flash_budget": b["under_flash_budget"],
        "under_ram_budget": b["under_ram_budget"],
        "test_acc": f"{rec['test']['acc']:.6f}",
        "best_val_acc": f"{t['best_val_acc']:.6f}",
        "best_epoch": t["best_epoch"],
        "epochs_completed": t["epochs_completed"],
        "epochs_target": t["epochs_target"],
        "steps": t["steps"],
        "final_train_loss": f"{t['final_train_loss']:.6f}",
        "wall_time_s": f"{t['wall_time_s']:.1f}",
        "sessions": t["sessions"],
        "precision": rec["precision_used"],
        "gpu": rec["gpu"]["name"],
        "node": rec["slurm"]["node"],
        "job_id": rec["slurm"]["job_id"],
        "array_task_id": rec["slurm"]["array_task_id"],
        "restart_count": rec["slurm"]["restart_count"],
        "git_commit": rec["git_commit"],
        "config_hash": rec["config_hash"],
        "record_path": str(path.relative_to(root)),
    }
    for c in CLASSES:
        row[f"test_acc_{c}"] = f"{rec['test']['per_class_acc'][c]:.6f}"
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", required=True, help="directory searched for record.json files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=".", help="paths in the CSV are relative to this")
    args = ap.parse_args()
    records_dir, root = Path(args.records), Path(args.root).resolve()
    schema = load_schema()
    rows = []
    for path in sorted(records_dir.rglob("record.json")):
        rec = read_record(path)
        validate_record(rec, schema)
        rows.append(row_from_record(rec, path.resolve(), root))
    rows.sort(key=lambda r: (r["name"], int(r["seed"])))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} records validated and written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
