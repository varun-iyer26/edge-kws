#!/usr/bin/env python
"""Training curves with every seed visible.

Usage: fig_curves.py --records results/<group> --out figures/<name>.pdf [--title TEXT]
       [--by family]

Reads every ``log.csv`` under the records directory. With ``--by family`` one
panel per family is drawn (seeds as faint traces, median bold); otherwise one
panel per configuration name.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from kws.records import read_record  # noqa: E402


def load_runs(records_dir: Path) -> list[dict]:
    runs = []
    for log in sorted(records_dir.rglob("log.csv")):
        rec_path = log.with_name("record.json")
        rec = read_record(rec_path) if rec_path.exists() else None
        rows = list(csv.DictReader(open(log)))
        if not rows:
            continue
        runs.append(
            {
                "dir": log.parent.name,
                "name": rec["name"] if rec else log.parent.name.rsplit("_s", 1)[0],
                "seed": rec["seed"] if rec else int(log.parent.name.rsplit("_s", 1)[1]),
                "family": rec["config"]["model"]["family"] if rec else "",
                "width": rec["config"]["model"]["width"] if rec else "",
                "epoch": np.array([int(r["epoch"]) for r in rows]),
                "val_acc": np.array([float(r["val_acc"]) for r in rows]),
                "train_loss": np.array([float(r["train_loss"]) for r in rows]),
                "complete": rec is not None,
            }
        )
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--by", default="name", choices=["name", "family"])
    args = ap.parse_args()
    runs = load_runs(Path(args.records))
    if not runs:
        raise SystemExit("no log.csv files found")
    groups = sorted({r[args.by] for r in runs})
    fig, axes = plt.subplots(2, len(groups), figsize=(4.2 * len(groups), 6.4), squeeze=False)
    for j, g in enumerate(groups):
        members = [r for r in runs if r[args.by] == g]
        ax_acc, ax_loss = axes[0, j], axes[1, j]
        n_epochs = max(len(r["epoch"]) for r in members)
        acc_matrix = np.full((len(members), n_epochs), np.nan)
        for i, r in enumerate(members):
            label = f"seed {r['seed']}" if args.by == "name" else f"{r['name']} s{r['seed']}"
            ax_acc.plot(r["epoch"], r["val_acc"], lw=0.8, alpha=0.5, label=label)
            ax_loss.plot(r["epoch"], r["train_loss"], lw=0.8, alpha=0.5)
            acc_matrix[i, : len(r["val_acc"])] = r["val_acc"]
        if len(members) > 1:
            med = np.nanmedian(acc_matrix, axis=0)
            ax_acc.plot(np.arange(1, n_epochs + 1), med, color="black", lw=2.0, label="median")
        ax_acc.set_title(f"{g} ({len(members)} runs)")
        ax_acc.set_xlabel("epoch")
        ax_acc.set_ylabel("validation accuracy (fraction)")
        ax_acc.set_ylim(min(0.5, float(np.nanmin(acc_matrix))), 1.0)
        ax_acc.grid(alpha=0.3)
        ax_loss.set_xlabel("epoch")
        ax_loss.set_ylabel("training loss (label-smoothed CE)")
        ax_loss.grid(alpha=0.3)
        if len(members) <= 8:
            ax_acc.legend(fontsize=7)
    if args.title:
        fig.suptitle(args.title)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out} from {len(runs)} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
