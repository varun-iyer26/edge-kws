#!/usr/bin/env python
"""Ablation table and figure: each variant against the base, paired by seed.

Usage: ablation.py --records results/runs/ablation --base tcn_w48
                   --csv results/ablation.csv --fig figures/ablation.pdf

For every variant and metric (overall and keyword-only test accuracy), the
table gives min, median, and max over seeds, each seed's paired delta from the
base run with the same seed, and a percentile bootstrap 95 percent interval
for the mean delta (resampling the seed deltas with replacement). With three
seeds there are only ten distinct bootstrap means, so the interval is wide and
coarse; it shows the spread of three numbers, not a population estimate. The
table says so in its ``note`` column. Output depends only on the inputs.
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

from kws.data import TARGET_WORDS  # noqa: E402
from kws.records import read_record  # noqa: E402

NOTE = ("three seeds: the bootstrap resamples three paired deltas (ten distinct means), "
        "so the 95% interval is wide and coarse")
LABELS = {"abl_no_augment": "no augmentation", "abl_half_second": "0.5 s input",
          "abl_mfcc10": "MFCC-10 input", "abl_depth_minus1": "depth - 1",
          "abl_depth_plus1": "depth + 1"}


def metrics(rec: dict, corrected: dict | None = None) -> dict:
    """Test metrics from the run record, or from its corrected re-score when given."""
    if corrected is None:
        acc, pc = rec["test"]["acc"], rec["test"]["per_class_acc"]
    else:
        t = corrected["caches"]["corrected"]["test"]
        acc, pc = t["acc_float"], t["per_class_float"]
    return {"test_acc": acc, "keyword_acc": float(np.mean([pc[w] for w in TARGET_WORDS]))}


def bootstrap_ci(d: np.ndarray, n: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", required=True)
    ap.add_argument("--base", required=True, help="name of the base configuration's runs")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--fig", required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corrected", action="store_true",
                    help="use eval_corrected/eval_corrected.json (held-out silence) per run")
    args = ap.parse_args()
    runs: dict[str, dict[int, dict]] = {}
    hw: dict[str, set] = {}
    for p in sorted(Path(args.records).rglob("record.json")):
        rec = read_record(p)
        corr = None
        if args.corrected:
            import json

            corr = json.loads((p.parent / "eval_corrected" / "eval_corrected.json").read_text())
        runs.setdefault(rec["name"], {})[rec["seed"]] = metrics(rec, corr)
        device = rec["gpu"]["name"] or "cpu"
        hw.setdefault(rec["name"], set()).add(f"{rec['precision_used']}/{device}")
    if args.base not in runs:
        raise SystemExit(f"no base runs named {args.base}")
    base = runs[args.base]
    names = [args.base] + sorted(n for n in runs if n != args.base)
    rows = []
    for name in names:
        for metric in ("test_acc", "keyword_acc"):
            seeds = sorted(runs[name])
            vals = np.array([runs[name][s][metric] for s in seeds])
            label = "base" if name == args.base else LABELS.get(name, name)
            row = {"variant": name, "label": label,
                   "metric": metric, "seeds": " ".join(map(str, seeds)),
                   "min": f"{vals.min():.4f}", "median": f"{np.median(vals):.4f}",
                   "max": f"{vals.max():.4f}"}
            if name != args.base:
                paired = [s for s in seeds if s in base]
                d = np.array([runs[name][s][metric] - base[s][metric] for s in paired])
                lo, hi = bootstrap_ci(d, args.bootstrap, args.seed)
                row.update({
                    "paired_seeds": " ".join(map(str, paired)),
                    "delta_per_seed_pts": " ".join(f"{100 * x:+.2f}" for x in d),
                    "delta_mean_pts": f"{100 * d.mean():+.2f}",
                    "delta_ci95_low_pts": f"{100 * lo:+.2f}",
                    "delta_ci95_high_pts": f"{100 * hi:+.2f}",
                    "all_seeds_same_sign": bool((d > 0).all() or (d < 0).all()),
                })
            row["hardware"] = " ".join(sorted(hw[name]))
            row["note"] = NOTE
            rows.append(row)
    cols = ["variant", "label", "metric", "seeds", "min", "median", "max", "paired_seeds",
            "delta_per_seed_pts", "delta_mean_pts", "delta_ci95_low_pts", "delta_ci95_high_pts",
            "all_seeds_same_sign", "hardware", "note"]
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, restval="")
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    seeds_all = sorted({s for r in runs.values() for s in r})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    x = np.arange(len(names))
    for ax, metric, title in ((axes[0], "test_acc", "test accuracy, 12 classes (fraction)"),
                              (axes[1], "keyword_acc",
                               "per-keyword accuracy averaged over 10 words (fraction)")):
        for si, s in enumerate(seeds_all):
            ys = [runs[n].get(s, {}).get(metric, np.nan) for n in names]
            ax.plot(x, ys, color=colors[si % len(colors)], lw=0.8, alpha=0.5)
            ax.scatter(x[1:], ys[1:], color=colors[si % len(colors)], s=28, zorder=3,
                       label=f"seed {s}")
            ax.scatter([0], [ys[0]], color=colors[si % len(colors)], marker="*", s=140,
                       zorder=4, edgecolors="black", linewidths=0.6)
        base_med = np.median([base[s][metric] for s in base])
        ax.axhline(base_med, color="black", ls="--", lw=0.9, label="base median")
        ax.set_xticks(x, [f"base\n{args.base}" if n == args.base else LABELS.get(n, n)
                          for n in names])
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    which = ("corrected test set (held-out silence)" if args.corrected
             else "original test set")
    fig.suptitle(f"Ablation from {args.base}, {which}: each seed a point (stars: base), lines "
                 "join the same seed; three seeds per variant", fontsize=10)
    fig.tight_layout()
    Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig)
    for r in rows:
        if "delta_mean_pts" in r:
            print(f"{r['variant']:16s} {r['metric']:11s} median {r['median']} "
                  f"deltas {r['delta_per_seed_pts']} mean {r['delta_mean_pts']} "
                  f"CI [{r['delta_ci95_low_pts']}, {r['delta_ci95_high_pts']}]")
    print(f"wrote {args.csv} and {args.fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
