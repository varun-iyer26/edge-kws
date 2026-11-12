#!/usr/bin/env python
"""Train one configuration with one seed; resumable.

Usage: train.py --config baseline --seed 0 --group baseline --runs-dir $KWS_RUNS_DIR
                --cache $KWS_CACHE_DIR/logmel40 --data-root $KWS_DATA_DIR/speech_commands_v0.02
                --splits-summary $KWS_RUNS_DIR/data/splits_summary.json
"""

from __future__ import annotations

import argparse
import sys

from kws.train import main_from_args


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="baseline", help="named config from kws.configs")
    ap.add_argument("--config-json", default=None, help="config JSON path (overrides --config)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--group", default="default")
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits-summary", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override the config's epoch count")
    ap.add_argument("--max-train-clips", type=int, default=None, help="for smoke tests only")
    return ap.parse_args(argv)


if __name__ == "__main__":
    main_from_args(parse())
    sys.exit(0)
