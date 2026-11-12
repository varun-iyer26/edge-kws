#!/usr/bin/env python
"""Sweep figure: test accuracy against parameters and against MACs, every seed a point.

Usage: fig_sweep.py --csv results/sweep.csv --out figures/sweep.pdf
                    [--reference results/baseline.csv]

Families are told apart by marker. Each configuration's median over seeds is
drawn as a larger hollow marker, and the Pareto frontier (no other median is
both cheaper and more accurate) is drawn through those medians. The MAC budget
is a vertical line on the MAC panel; the parameter panel marks the flash budget
at one byte per parameter, which ignores the per-channel bias, scale, and zero
point bytes counted in the int8 export.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

from kws.budget import FLASH_BUDGET_BYTES, MAC_BUDGET  # noqa: E402

MARKERS = {"dscnn": "o", "tcn": "^", "cnn2d": "s"}
COLORS = {"dscnn": "#1f77b4", "tcn": "#d62728", "cnn2d": "#2ca02c"}
LABELS = {"dscnn": "depthwise-separable CNN", "tcn": "temporal conv (dilated)", "cnn2d": "2-D CNN"}


def load(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pareto(points: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Points not dominated by a cheaper-or-equal, more accurate point, sorted by cost."""
    front, best = [], -np.inf
    for x, y, name in sorted(points, key=lambda p: (p[0], -p[1])):
        if y > best:
            front.append((x, y, name))
            best = y
    return front


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--reference", default=None, help="CSV of a reference group (drawn in gray)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-set", default="original test set",
                    help="which test set the accuracies come from, for the title")
    args = ap.parse_args()
    rows = load(Path(args.csv))
    ref = load(Path(args.reference)) if args.reference else []
    seeds = sorted({int(r["seed"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    fronts = {}
    for ax, xkey, xlabel in (
        (axes[0], "params_trainable", "trainable parameters"),
        (axes[1], "macs", "multiply-accumulates per inference"),
    ):
        medians = []
        for fam in sorted({r["family"] for r in rows}):
            fam_rows = [r for r in rows if r["family"] == fam]
            xs = [float(r[xkey]) for r in fam_rows]
            ys = [float(r["test_acc"]) for r in fam_rows]
            ax.scatter(xs, ys, marker=MARKERS[fam], color=COLORS[fam], s=22, alpha=0.75,
                       label=f"{LABELS[fam]}, each seed")
            for name in sorted({r["name"] for r in fam_rows}):
                cfg = [r for r in fam_rows if r["name"] == name]
                x = float(cfg[0][xkey])
                y = float(np.median([float(r["test_acc"]) for r in cfg]))
                medians.append((x, y, name))
                ax.scatter([x], [y], marker=MARKERS[fam], facecolors="none",
                           edgecolors=COLORS[fam], s=110, linewidths=1.4)
                ax.annotate(name, (x, y), textcoords="offset points", xytext=(-4, 9), fontsize=7,
                            ha="right")
        front = pareto(medians)
        fronts[xkey] = [p[2] for p in front]
        ax.plot([p[0] for p in front], [p[1] for p in front], color="black", lw=1.2, ls="--",
                label="Pareto frontier of medians")
        if ref:
            ax.scatter([float(r[xkey]) for r in ref], [float(r["test_acc"]) for r in ref],
                       marker="x", color="gray", s=28,
                       label=f"{ref[0]['name']} reference, each seed")
        if xkey == "macs":
            ax.axvline(MAC_BUDGET, color="black", lw=1.0)
            ax.text(MAC_BUDGET, 0.98, "MAC budget (2.0M) ", rotation=90, va="top", ha="right",
                    fontsize=8, transform=ax.get_xaxis_transform())
        else:
            ax.axvline(FLASH_BUDGET_BYTES, color="black", lw=1.0)
            ax.text(FLASH_BUDGET_BYTES, 0.98, "flash budget at 1 byte/parameter ", rotation=90,
                    va="top", ha="right", fontsize=8, transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("test accuracy (fraction, 12 classes)")
    fig.legend(*axes[1].get_legend_handles_labels(), fontsize=7, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        f"Architecture sweep, {args.test_set}\n{len(rows)} runs, seeds {seeds} per configuration "
        "(hollow markers: median over seeds; three seeds give wide intervals)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}: {len(rows)} runs; frontier by parameters "
          f"{fronts['params_trainable']}, by MACs {fronts['macs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
