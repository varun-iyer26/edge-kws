#!/usr/bin/env python
"""Write the job list a SLURM array consumes: one line per (config, seed).

Usage: make_jobs.py --group baseline|sweep|ablation [--base dscnn_w24] [--seeds 5]
                    [--out slurm/jobs/<group>.txt]

Each line is ``<config-name> <seed> <config-json-or-dash>``; for ablations the
config is materialized to a JSON file next to the list, since those variants
are derived from the chosen base configuration rather than named in the
registry.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kws.configs import ablation_configs, baseline_config, sweep_configs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", required=True, choices=["baseline", "sweep", "ablation"])
    ap.add_argument("--base", default=None, help="sweep config name the ablations start from")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out or f"slurm/jobs/{args.group}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.group == "baseline":
        configs = {"baseline": baseline_config()}
    elif args.group == "sweep":
        configs = sweep_configs()
    else:
        if not args.base:
            raise SystemExit("--base is required for ablations")
        base = sweep_configs()[args.base]
        configs = ablation_configs(base)
        base_copy = json.loads(json.dumps(base))
        base_copy["name"] = "abl_base"
        configs = {"abl_base": base_copy, **configs}
    lines = []
    for name, cfg in configs.items():
        cfg_path = "-"
        if args.group == "ablation":
            cfg_file = out.parent / f"{args.group}_{name}.json"
            cfg_file.write_text(json.dumps(cfg, indent=1) + "\n")
            cfg_path = str(cfg_file)
        for seed in range(args.seeds):
            lines.append(f"{name} {seed} {cfg_path}")
    out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} jobs -> {out} (array indices 0-{len(lines) - 1})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
