#!/usr/bin/env python
"""Re-render validation and test silence from recordings the training set never saw.

Usage: fix_silence.py --root $KWS_DATA_DIR/speech_commands_v0.02
                      --splits $KWS_DATA_DIR/splits.json --cache $KWS_CACHE_DIR/logmel40
                      --out-cache $KWS_CACHE_DIR/logmel40_silence_heldout
                      --summary $KWS_RUNS_DIR/data/silence_heldout.json

The original split rendered silence in every split from the four training
noise recordings, so every validation and test silence item overlapped a
training silence segment (see NOTES.md). This script keeps every item, its
order, its label, its gain, and its one-second length, and replaces only the
source audio of validation and test silence items: each is drawn from the two
held-out recordings (kws.data.HELDOUT_NOISE), validation from the first half
of each recording and test from the second half, so the two evaluation splits
do not share audio either. Offsets and file choice come from a NumPy generator
seeded from (seed, split index). Training data is untouched.

The corrected cache directory holds new wav_validation.npy and wav_test.npy
(non-silence rows byte-identical to the originals, which is checked), copies
of their labels, and symbolic links to the training waveforms and labels, so
calibration and QAT read the same training data. The original cache, split
file, and run records are not modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from kws.data import CLASSES, CLIP_SAMPLES, HELDOUT_NOISE, SILENCE, load_noise_files, render_silence

SPLIT_INDEX = {"validation": 1, "test": 2}
HALF = {"validation": 0, "test": 1}


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out-cache", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    splits = json.loads(Path(args.splits).read_text())
    noise = load_noise_files(args.root, list(HELDOUT_NOISE))
    names = sorted(noise)
    src, out = Path(args.cache), Path(args.out_cache)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"method": __doc__.split("\n\n")[1].replace("\n", " "), "seed": args.seed,
               "source_files": names, "splits": {}}
    for f in ("wav_train.npy", "labels_train.npy"):
        link = out / f
        if not link.exists():
            os.symlink(src / f, link)
    sil = CLASSES.index(SILENCE)
    for split, si in SPLIT_INDEX.items():
        items = splits["splits"][split]
        orig = np.load(src / f"wav_{split}.npy", mmap_mode="r")
        labels = np.load(src / f"labels_{split}.npy")
        assert len(items) == len(orig) == len(labels)
        new = np.array(orig)
        rng = np.random.default_rng([args.seed, 7, si])
        rendered = []
        for i, it in enumerate(items):
            if "silence" not in it:
                continue
            assert labels[i] == sil
            name = names[int(rng.integers(len(names)))]
            x = noise[name]
            half = len(x) // 2
            lo = HALF[split] * half
            off = lo + int(rng.integers(0, half - CLIP_SAMPLES + 1))
            gain = float(it["silence"]["gain"])
            new[i] = render_silence(x, off, gain)
            rendered.append({"row": i, "noise": name, "offset": off, "gain": gain,
                             "replaces": it["silence"]})
        keep = labels != sil
        assert np.array_equal(new[keep], np.asarray(orig)[keep]), "non-silence rows changed"
        assert new.shape == orig.shape and new.dtype == np.int16
        np.save(out / f"wav_{split}.npy", new)
        np.save(out / f"labels_{split}.npy", labels)
        by_file = {n: sum(r["noise"] == n for r in rendered) for n in names}
        summary["splits"][split] = {
            "items": int(len(items)), "silence_items_rerendered": len(rendered),
            "per_file": by_file,
            "half_of_each_recording": ["first", "second"][HALF[split]],
            "wav_sha256_original": sha(np.asarray(orig)), "wav_sha256_corrected": sha(new),
            "non_silence_rows_identical": True,
            "rerendered": rendered,
        }
        print(f"{split}: re-rendered {len(rendered)} of {len(items)} items from {by_file}")
    Path(args.summary).write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {out} and {args.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
