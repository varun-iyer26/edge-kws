#!/usr/bin/env python
"""Phase 1 figures: class histogram per split, and waveform plus log-mel for one clip per keyword.

Usage: fig_data.py --summary results/splits_summary.json --subset data/subset --out figures/

The histogram uses the full-dataset split summary. The example clips come
from the local subset, which holds real clips drawn from the dataset; the
caption of each panel names the file so the figure is traceable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from kws.data import CLASSES, SPLITS, TARGET_WORDS, load_json, load_wav_int16  # noqa: E402
from kws.features import FeatureConfig, FrontEnd, pcm16_to_float  # noqa: E402


def class_histogram(summary: dict, out: Path, silence_note: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    for ax, split in zip(axes, SPLITS, strict=True):
        counts = [summary["counts"][split][c] for c in CLASSES]
        ax.bar(range(len(CLASSES)), counts, color="#4C72B0")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"{split} ({sum(counts):,} clips)")
        ax.set_ylabel("clips")
        for i, c in enumerate(counts):
            ax.text(i, c, f"{c}", ha="center", va="bottom", fontsize=6)
    fig.suptitle(
        "Twelve-class split sizes (unknown and silence are 10% of the keyword count each; "
        f"{silence_note})"
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def keyword_examples(subset: Path, out: Path) -> list[str]:
    cfg = FeatureConfig()
    fe = FrontEnd(cfg)
    fig, axes = plt.subplots(2, len(TARGET_WORDS), figsize=(20, 5.6),
                             gridspec_kw={"hspace": 0.55})
    used = []
    for j, word in enumerate(TARGET_WORDS):
        wav_path = sorted((subset / word).glob("*.wav"))[0]
        used.append(f"{word}/{wav_path.name}")
        x = load_wav_int16(wav_path)
        t = np.arange(len(x)) / cfg.sample_rate
        axes[0, j].plot(t, x / 32768.0, lw=0.4, color="#333333")
        axes[0, j].set_ylim(-1, 1)
        axes[0, j].set_title(f'"{word}"\n{wav_path.name}', fontsize=8)
        axes[0, j].set_xlabel("time (s)", fontsize=7)
        with torch.no_grad():
            feats = fe(pcm16_to_float(x))[0].numpy()  # (98, 40)
        im = axes[1, j].imshow(
            feats.T,
            origin="lower",
            aspect="auto",
            cmap="magma",
            extent=[0, cfg.clip_seconds, 0, cfg.n_mels],
        )
        axes[1, j].set_xlabel("time (s)", fontsize=7)
        if j == 0:
            axes[0, j].set_ylabel("amplitude (full scale = 1)")
            axes[1, j].set_ylabel("mel bin")
        else:
            axes[0, j].set_yticklabels([])
            axes[1, j].set_yticklabels([])
    fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.01, pad=0.005, label="log power")
    fig.suptitle(
        "One real clip per keyword: waveform (top) and 40-bin log-mel, "
        "30 ms window, 10 ms hop (bottom)"
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return used


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corrected", action="store_true",
                    help="validation and test silence re-rendered from held-out recordings")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    note = ("silence clips are synthesized: from training noise recordings for train, from the "
            "held-out recordings for validation and test" if args.corrected else
            "silence clips are synthesized from training noise recordings")
    name = "data_class_histogram_corrected.pdf" if args.corrected else "data_class_histogram.pdf"
    class_histogram(load_json(args.summary), out / name, note)
    used = keyword_examples(Path(args.subset), out / "data_keyword_examples.pdf")
    print("wrote", out / name)
    print("wrote", out / "data_keyword_examples.pdf", "using", used)
    return 0


if __name__ == "__main__":
    sys.exit(main())
