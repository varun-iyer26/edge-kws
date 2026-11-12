#!/usr/bin/env python
"""Build the waveform and clean-feature caches for every split.

Usage: cache_features.py --root DATASET --splits splits.json --out CACHE_DIR
                         [--kind logmel|mfcc] [--device cpu|cuda] [--batch-size 512]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from kws.cache import build_feature_cache, build_waveform_cache
from kws.data import SPLITS, load_json
from kws.features import FeatureConfig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", default="logmel", choices=["logmel", "mfcc"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--only", nargs="*", default=list(SPLITS), help="splits to build")
    ap.add_argument("--skip-waveforms", action="store_true")
    args = ap.parse_args()

    split_def = load_json(args.splits)
    t0 = time.time()
    if not args.skip_waveforms:
        info = build_waveform_cache(args.root, split_def, args.out, splits=tuple(args.only))
        print("waveforms:", json.dumps(info), f"({time.time() - t0:.0f}s)", flush=True)
    cfg = FeatureConfig(kind=args.kind)
    meta = build_feature_cache(
        args.out, cfg, splits=tuple(args.only), batch_size=args.batch_size, device=args.device
    )
    print("features:", json.dumps(meta["splits"]), f"({time.time() - t0:.0f}s)")
    if "train_mean" in meta:
        print(f"train mean {meta['train_mean']:.4f} std {meta['train_std']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
