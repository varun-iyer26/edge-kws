#!/usr/bin/env python
"""Draw a fixed-size, stratified subset of the dataset for local unit tests.

Usage: make_subset.py --root DATASET --out DIR [--n 2000] [--seed 0] [--parent-manifest PATH]

Every word appears in every split (train, validation, test) so the split logic
and the twelve-class protocol can be exercised locally. The subset carries its
own list files, the full background-noise folder, and a manifest with
``"subset": true`` so it can never be mistaken for the dataset.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from kws.data import NOISE_DIR, SPLITS, save_json, scan_dataset

PER_WORD_PER_SPLIT = {"train": 40, "validation": 8, "test": 8}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parent-manifest", default=None)
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    clips, noise_files = scan_dataset(root)
    words = sorted({c.word for c in clips})
    groups: dict[tuple[str, str], list] = {}
    for c in clips:
        groups.setdefault((c.word, c.split), []).append(c)

    rng = np.random.default_rng(args.seed)
    base = sum(PER_WORD_PER_SPLIT.values()) * len(words)
    extra = args.n - base
    if extra < 0:
        raise SystemExit(f"--n {args.n} is below the per-word minimum {base}")
    chosen = []
    for wi, word in enumerate(words):
        for split in SPLITS:
            want = PER_WORD_PER_SPLIT[split]
            if split == "train":
                # Spread the remainder one clip per word until it is used up.
                want += 1 if wi < extra else 0
                if wi == len(words) - 1 and extra > len(words):
                    want += extra - len(words)
            pool = groups.get((word, split), [])
            if len(pool) < want:
                raise SystemExit(f"{word}/{split} has {len(pool)} clips, need {want}")
            idx = rng.choice(len(pool), size=want, replace=False)
            chosen.extend(pool[i] for i in sorted(idx.tolist()))
    assert len(chosen) == args.n, len(chosen)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    val_lines, test_lines = [], []
    word_counts: dict[str, int] = {}
    for c in chosen:
        src, dst = root / c.path, out / c.path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        word_counts[c.word] = word_counts.get(c.word, 0) + 1
        if c.split == "validation":
            val_lines.append(c.path)
        elif c.split == "test":
            test_lines.append(c.path)
    (out / "validation_list.txt").write_text("\n".join(val_lines) + "\n")
    (out / "testing_list.txt").write_text("\n".join(test_lines) + "\n")
    shutil.copytree(root / NOISE_DIR, out / NOISE_DIR)
    for name in ("README.md", "LICENSE"):
        if (root / name).exists():
            shutil.copy2(root / name, out / name)

    parent = None
    if args.parent_manifest:
        pm = json.loads(Path(args.parent_manifest).read_text())
        parent = {k: pm.get(k) for k in ("url", "archive_sha256", "archive_bytes", "n_clips")}
    manifest = {
        "subset": True,
        "purpose": "local unit tests only; not used for any reported number",
        "n_clips": len(chosen),
        "seed": args.seed,
        "per_word_per_split": PER_WORD_PER_SPLIT,
        "words": words,
        "word_counts": dict(sorted(word_counts.items())),
        "split_sizes": {
            "train": len(chosen) - len(val_lines) - len(test_lines),
            "validation": len(val_lines),
            "test": len(test_lines),
        },
        "noise_files": noise_files,
        "parent": parent,
        "created_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    save_json(manifest, out / "subset_manifest.json")
    print(f"subset of {len(chosen)} clips written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
