#!/usr/bin/env python
"""Write the twelve-class split definition and a compact summary.

Usage: build_splits.py --root DATASET --out splits.json --summary summary.json [--seed 0]

The full definition lists every item; the summary holds the seed, per-class
counts per split, the noise-file assignment, and the SHA-256 of the full file,
and is small enough to commit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kws.data import build_splits, check_split_integrity, save_json
from kws.utils import sha256_file


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    splits = build_splits(args.root, seed=args.seed)
    check_split_integrity(splits)
    save_json(splits, args.out)
    summary = {k: v for k, v in splits.items() if k != "splits"}
    summary["items_per_split"] = {k: len(v) for k, v in splits["splits"].items()}
    summary["splits_file"] = Path(args.out).name
    summary["splits_sha256"] = sha256_file(args.out)
    save_json(summary, args.summary)
    for split, counts in splits["counts"].items():
        print(split, counts)
    print(f"splits -> {args.out}; summary -> {args.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
