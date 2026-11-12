#!/usr/bin/env python
"""Render the demo logs and posterior traces into one image (not a screen capture).

Usage: fig_demo.py --live results/demo_log.txt results/demo_trace.csv
                   --replay results/demo_replay_log.txt results/demo_replay_trace.csv
                   --out figures/demo.png

Each row plots the smoothed posteriors the demo computed every 100 ms (silence,
unknown, and the largest keyword) with the detection threshold, and prints the
demo's own log lines beside it. Everything shown is read from the files.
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

KW = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]


def panel(ax, tax, log: Path, trace: Path, title: str, threshold: float = 0.7) -> None:
    rows = list(csv.DictReader(open(trace, newline="")))
    t = np.array([float(r["t_s"]) for r in rows])
    sil = np.array([float(r["p_silence"]) for r in rows])
    unk = np.array([float(r["p_unknown"]) for r in rows])
    kw = np.array([[float(r[f"p_{k}"]) for k in KW] for r in rows])
    ax.plot(t, sil, color="gray", lw=1.2, label="silence")
    ax.plot(t, unk, color="tab:orange", lw=1.2, label="unknown")
    ax.plot(t, kw.max(axis=1), color="tab:blue", lw=1.6, label="largest keyword")
    ax.axhline(threshold, color="black", ls=":", lw=0.9, label=f"threshold {threshold}")
    for line in Path(log).read_text().splitlines():
        if "DETECTED" in line:
            ts = float(line.split("]")[0].strip("[ s"))
            word = line.split("'")[1]
            ax.axvline(ts, color="tab:green", lw=0.8, alpha=0.6)
            ax.text(ts, 1.02, word, rotation=90, fontsize=7, va="bottom", ha="center",
                    transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.0)
    ax.set_xlim(0, t.max())
    ax.set_xlabel("time (s)")
    ax.set_ylabel("smoothed posterior")
    ax.set_title(title, fontsize=9, loc="left", pad=22)
    ax.legend(fontsize=7, loc="center right")
    ax.grid(alpha=0.3)
    text = "\n".join(ln if len(ln) < 95 else ln[:92] + "..." for ln in
                     Path(log).read_text().splitlines() if not ln.startswith("replay file") and
                     not ln.startswith("yes/"))
    tax.axis("off")
    tax.text(0, 1, text, family="monospace", fontsize=6.3, va="top")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", nargs=2, required=True)
    ap.add_argument("--replay", nargs=2, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--live-title", default="Live microphone, 20 s (MacBook Pro microphone): "
                    "no detections, peak input amplitude 0.037")
    args = ap.parse_args()
    n = 2 if args.replay else 1
    fig, axes = plt.subplots(n, 2, figsize=(15, 3.8 * n), squeeze=False,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    panel(axes[0, 0], axes[0, 1], Path(args.live[0]), Path(args.live[1]), args.live_title)
    if args.replay:
        panel(axes[1, 0], axes[1, 1], Path(args.replay[0]), Path(args.replay[1]),
              "Pipeline check: file replay of ten real test clips through the same code")
    fig.suptitle("Keyword-spotting demo, int8 ONNX (tcn_w48 seed 1, PTQ). Rendered from the demo's "
                 "log and trace files; not a screen capture.", fontsize=10)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
