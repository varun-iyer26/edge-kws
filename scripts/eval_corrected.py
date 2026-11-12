#!/usr/bin/env python
"""Original against corrected evaluation for every re-scored run.

Usage: eval_corrected.py --runs results/runs --summary results/data/splits_summary.json
                         --out results/eval_corrected.csv

Reads every ``eval_corrected/eval_corrected.json`` (written by
``scripts/quantize.py --eval-only``), which scores a run's float model, and any
int8 models it has, on the original caches and on the caches whose validation
and test silence items were re-rendered from held-out recordings
(``scripts/fix_silence.py``). Rows with ``row_type`` "run" give, per run and
seed: original and corrected 12-class test accuracy, silence-class accuracy
both ways, 11-class accuracy with silence excluded (identical both ways by
construction, which is checked), validation accuracy both ways, and int8
accuracies where present. Rows with ``row_type`` "config" give, per
configuration, the paired per-seed deltas (corrected minus original) and a
percentile bootstrap 95 percent interval of their mean. Three seeds per
configuration make that interval wide and coarse. Output depends only on the
inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from kws.data import CLASSES, SILENCE

NOTE = "three seeds: bootstrap over three paired deltas (ten distinct means); wide and coarse"


def acc11(per_class: dict, counts: dict) -> float:
    keep = [c for c in CLASSES if c != SILENCE]
    return sum(per_class[c] * counts[c] for c in keep) / sum(counts[c] for c in keep)


def boot(d: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    counts = json.loads(Path(args.summary).read_text())["counts"]["test"]
    runs = []
    for p in sorted(Path(args.runs).rglob("eval_corrected/eval_corrected.json")):
        r = json.loads(p.read_text())
        o, c = r["caches"]["original"], r["caches"]["corrected"]
        a11o = acc11(o["test"]["per_class_float"], counts)
        a11c = acc11(c["test"]["per_class_float"], counts)
        if abs(a11o - a11c) > 1e-12:
            raise SystemExit(f"{p}: 11-class accuracy differs ({a11o} vs {a11c})")
        if abs(o["test"]["acc_float"] - r["record_test_acc"]) > 2e-3:
            print(f"warning {p}: original re-score {o['test']['acc_float']:.4f} vs record "
                  f"{r['record_test_acc']:.4f}", file=sys.stderr)
        row = {
            "row_type": "run", "group": r["group"], "name": r["name"], "seed": r["seed"],
            "test_acc_original": f"{o['test']['acc_float']:.6f}",
            "test_acc_corrected": f"{c['test']['acc_float']:.6f}",
            "delta_pts": f"{100 * (c['test']['acc_float'] - o['test']['acc_float']):+.2f}",
            "silence_acc_original": f"{o['test']['per_class_float'][SILENCE]:.6f}",
            "silence_acc_corrected": f"{c['test']['per_class_float'][SILENCE]:.6f}",
            "test_acc_11class_no_silence": f"{a11o:.6f}",
            "val_acc_original": f"{o['validation']['acc_float']:.6f}",
            "val_acc_corrected": f"{c['validation']['acc_float']:.6f}",
            "record_test_acc": f"{r['record_test_acc']:.6f}",
        }
        int8 = sorted(k for k in c["test"] if k.startswith("acc_int8_"))
        row["int8_models"] = " ".join(k.removeprefix("acc_int8_") for k in int8)
        row["int8_test_acc_original"] = " ".join(f"{o['test'][k]:.4f}" for k in int8)
        row["int8_test_acc_corrected"] = " ".join(f"{c['test'][k]:.4f}" for k in int8)
        row["int8_silence_corrected"] = " ".join(
            f"{c['test'][k.replace('acc_', 'per_class_')][SILENCE]:.4f}" for k in int8)
        row["source"] = str(p)
        runs.append(row)
    runs.sort(key=lambda x: (x["group"], x["name"], int(x["seed"])))
    configs = []
    for key in sorted({(x["group"], x["name"]) for x in runs}):
        mine = [x for x in runs if (x["group"], x["name"]) == key]
        d = np.array([float(x["test_acc_corrected"]) - float(x["test_acc_original"]) for x in mine])
        so = np.array([float(x["silence_acc_original"]) for x in mine])
        sc = np.array([float(x["silence_acc_corrected"]) for x in mine])
        corr = np.array([float(x["test_acc_corrected"]) for x in mine])
        lo, hi = boot(d)
        configs.append({
            "row_type": "config", "group": key[0], "name": key[1],
            "seed": " ".join(x["seed"].__str__() for x in mine),
            "test_acc_original": f"{np.median([float(x['test_acc_original']) for x in mine]):.6f}",
            "test_acc_corrected": f"{np.median(corr):.6f}",
            "delta_pts": " ".join(f"{100 * v:+.2f}" for v in d),
            "delta_mean_pts": f"{100 * d.mean():+.2f}",
            "delta_ci95_low_pts": f"{100 * lo:+.2f}", "delta_ci95_high_pts": f"{100 * hi:+.2f}",
            "silence_acc_original": f"{np.median(so):.6f}",
            "silence_acc_corrected": f"{np.median(sc):.6f}",
            "corrected_min_median_max": f"{corr.min():.4f} {np.median(corr):.4f} {corr.max():.4f}",
            "note": NOTE,
        })
    cols = ["row_type", "group", "name", "seed", "test_acc_original", "test_acc_corrected",
            "delta_pts", "delta_mean_pts", "delta_ci95_low_pts", "delta_ci95_high_pts",
            "silence_acc_original", "silence_acc_corrected", "test_acc_11class_no_silence",
            "val_acc_original", "val_acc_corrected", "corrected_min_median_max",
            "record_test_acc", "int8_models", "int8_test_acc_original", "int8_test_acc_corrected",
            "int8_silence_corrected", "note", "source"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, restval="")
        w.writeheader()
        w.writerows(runs + configs)
    for x in configs:
        print(f"{x['group']:9s} {x['name']:16s} orig {x['test_acc_original']} corr "
              f"{x['test_acc_corrected']} deltas {x['delta_pts']} CI [{x['delta_ci95_low_pts']}, "
              f"{x['delta_ci95_high_pts']}] silence {x['silence_acc_original']} -> "
              f"{x['silence_acc_corrected']}")
    print(f"wrote {args.out}: {len(runs)} runs, {len(configs)} configurations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
