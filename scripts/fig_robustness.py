#!/usr/bin/env python
"""Accuracy against held-out-noise SNR: one faint line per seed, the median bold.

Usage: fig_robustness.py --csv results/robustness.csv --out figures/robustness.pdf

Columns of panels: overall accuracy, the ten keywords, silence, unknown
(silence and unknown fail differently, so they are never pooled). One line
style per (configuration, variant). A dotted line marks 90 percent.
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

PANELS = [("acc", "all 12 classes"), ("acc_keywords", "10 keywords"),
          ("acc_silence", "silence"), ("acc_unknown", "unknown")]
X_ORDER = ["clean", "10", "5", "0"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    snrs = [s for s in X_ORDER if any(r["snr_db"] == s for r in rows)]
    groups = sorted({(r["name"], r["variant"]) for r in rows})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(15, 3.9), sharey=True)
    x = np.arange(len(snrs))
    for ax, (col, title) in zip(axes, PANELS, strict=True):
        for gi, (name, variant) in enumerate(groups):
            color = colors[gi % len(colors)]
            mine = [r for r in rows if r["name"] == name and r["variant"] == variant]
            seeds = sorted({int(r["seed"]) for r in mine})
            mat = np.full((len(seeds), len(snrs)), np.nan)
            for si, s in enumerate(seeds):
                for xi, snr in enumerate(snrs):
                    v = [float(r[col]) for r in mine if int(r["seed"]) == s and r["snr_db"] == snr]
                    if v:
                        mat[si, xi] = v[0]
                ax.plot(x, mat[si], color=color, lw=0.8, alpha=0.35)
            ax.plot(x, np.nanmedian(mat, axis=0), color=color, lw=2.2, marker="o", ms=4,
                    label=f"{name} {variant.upper()} (median of {len(seeds)} seeds)")
        ax.axhline(0.9, color="black", lw=0.8, ls=":")
        ax.set_xticks(x, [s if s == "clean" else f"{s} dB" for s in snrs])
        ax.set_xlabel("SNR, held-out noise (exercise bike, running tap)")
        ax.set_title(title)
        if col == "acc_silence":
            ax.text(0.03, 0.04, "base clips and added noise share the\ntwo held-out recordings; "
                    "the rise\nwith noise is an artifact of that", transform=ax.transAxes,
                    fontsize=7, va="bottom")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("int8 test accuracy (fraction)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("int8 accuracy under held-out background noise, corrected test set; faint lines "
                 "are individual seeds, bold lines the median; dotted line at 0.90", fontsize=10)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
