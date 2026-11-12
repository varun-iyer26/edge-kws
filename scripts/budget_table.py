#!/usr/bin/env python
"""Static resource table for every named configuration, before any training.

Usage: budget_table.py --out results/model_budgets.csv

Uses the hook-based counter on an untrained instance of each model, which is
exact for MACs, folded weight count, and activation sizes because none of
those depend on the weights' values.
"""

from __future__ import annotations

import argparse
import csv
import sys

import torch

from kws.budget import FLASH_BUDGET_BYTES, MAC_BUDGET, RAM_BUDGET_BYTES, measure
from kws.configs import baseline_config, sweep_configs
from kws.features import FeatureConfig
from kws.models import ModelConfig, build_model

COLUMNS = [
    "name",
    "family",
    "width",
    "depth",
    "input_frames",
    "input_bins",
    "macs",
    "params_trainable",
    "weights_folded",
    "flash_bytes_est",
    "peak_activation_bytes_est",
    "mac_budget",
    "flash_budget_bytes",
    "ram_budget_bytes",
    "under_mac_budget",
    "under_flash_budget",
    "under_ram_budget",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    configs = {"baseline": baseline_config(), **sweep_configs()}
    rows = []
    for name, cfg in configs.items():
        fc = FeatureConfig.from_dict(cfg["feature"])
        model = build_model(ModelConfig.from_dict(cfg["model"]))
        b = measure(model, torch.zeros(1, *fc.shape)).to_dict()
        rows.append(
            {
                "name": name,
                "family": cfg["model"]["family"],
                "width": cfg["model"]["width"],
                "depth": cfg["model"]["depth"],
                "input_frames": fc.n_frames,
                "input_bins": fc.n_features,
                "macs": b["macs"],
                "params_trainable": b["params_trainable"],
                "weights_folded": b["weights_folded"],
                "flash_bytes_est": b["flash_bytes_est"],
                "peak_activation_bytes_est": b["peak_activation_bytes_est"],
                "mac_budget": MAC_BUDGET,
                "flash_budget_bytes": FLASH_BUDGET_BYTES,
                "ram_budget_bytes": RAM_BUDGET_BYTES,
                "under_mac_budget": b["under_mac_budget"],
                "under_flash_budget": b["under_flash_budget"],
                "under_ram_budget": b["under_ram_budget"],
            }
        )
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"{r['name']:<10} MACs {r['macs']:>10,}  weights {r['weights_folded']:>7,}  "
            f"flash {r['flash_bytes_est']:>7,} B  peak act {r['peak_activation_bytes_est']:>7,} B  "
            f"ok(mac/flash/ram)={int(r['under_mac_budget'])}{int(r['under_flash_budget'])}"
            f"{int(r['under_ram_budget'])}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
