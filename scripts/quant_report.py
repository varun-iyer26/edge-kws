#!/usr/bin/env python
"""Tables and measurements for quantized runs: quant.csv, budget.csv, latency, confusion.

Usage: quant_report.py --runs <run-dir> ... --cache <dir with wav_test.npy, labels_test.npy>
                       --results results [--latency] [--confusion-variant qat]

- results/quant.csv: one row per run with float, PTQ, and QAT test accuracy
  (from <run>/quant/quant_record.json) and the ONNX-versus-PyTorch agreement.
- results/budget.csv: one row per (configuration, variant) with int8 flash
  (ONNX initializer bytes), peak activation RAM (liveness pass), and MACs, each
  beside its budget and a pass flag.
- --latency: onnxruntime on this machine, one intra-op and one inter-op thread,
  sequential execution, batch 1, 50 warmup then 200 timed runs over real test
  clips; p50, p90, and max in milliseconds. This is a host-CPU measurement
  used as an estimate for the microcontroller, not a microcontroller measurement.
- --confusion-variant: per-seed confusion matrices of that variant's int8 model
  on the clean test set and the per-cell median across seeds, row-normalized,
  with the most confused keyword pairs (both directions summed).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from kws.budget import FLASH_BUDGET_BYTES, MAC_BUDGET, RAM_BUDGET_BYTES
from kws.data import CLASSES, TARGET_WORDS
from kws.features import FeatureConfig, FrontEnd, pcm16_to_float
from kws.quant import (
    export_onnx,
    flash_bytes,
    int8_forward,
    load_qmodel,
    peak_activation_bytes,
    quantize_input,
)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def latency_ms(onnx_model, xq: np.ndarray, warmup: int, timed: int) -> dict:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(onnx_model.SerializeToString(), opts,
                                providers=["CPUExecutionProvider"])
    for i in range(warmup):
        sess.run(None, {"x_q": xq[i % len(xq)][None]})
    t = []
    for i in range(timed):
        x = xq[(warmup + i) % len(xq)][None]
        t0 = time.perf_counter()
        sess.run(None, {"x_q": x})
        t.append((time.perf_counter() - t0) * 1e3)
    t = np.array(t)
    return {"p50_ms": float(np.percentile(t, 50)), "p90_ms": float(np.percentile(t, 90)),
            "max_ms": float(t.max()), "warmup": warmup, "timed": timed}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--confusion-variant", default=None)
    args = ap.parse_args()
    res = Path(args.results)
    wav = np.load(Path(args.cache) / "wav_test.npy", mmap_mode="r")
    labels = np.load(Path(args.cache) / "labels_test.npy")
    audio = pcm16_to_float(torch.from_numpy(np.array(wav)))

    quant_rows, budget_rows, conf = [], {}, {}
    for run in map(Path, args.runs):
        rec = json.loads((run / "record.json").read_text())
        q = json.loads((run / "quant" / "quant_record.json").read_text())
        pt, qa = q["ptq"]["test"], q.get("qat", {}).get("test")
        quant_rows.append({
            "name": rec["name"], "seed": rec["seed"],
            "test_acc_float": f"{pt['acc_float']:.6f}",
            "test_acc_ptq": f"{pt['acc_int8_torch']:.6f}",
            "test_acc_qat": f"{qa['acc_int8_torch']:.6f}" if qa else "",
            "ptq_drop_pts": f"{100 * (pt['acc_float'] - pt['acc_int8_torch']):.2f}",
            "qat_drop_pts": f"{100 * (pt['acc_float'] - qa['acc_int8_torch']):.2f}" if qa else "",
            "onnx_logit_exact_ptq": f"{pt['onnx_vs_torch_int8']['logit_exact_fraction']:.6f}",
            "onnx_logit_exact_qat":
                f"{qa['onnx_vs_torch_int8']['logit_exact_fraction']:.6f}" if qa else "",
            "calibration_clips": q["calibration"]["clips"],
            "qat_epochs": q.get("qat", {}).get("epochs", ""),
            "quant_record": str(run / "quant" / "quant_record.json"),
        })
        fe = FrontEnd(FeatureConfig.from_dict(rec["config"]["feature"]))
        with torch.no_grad():
            feats = torch.cat([fe(audio[i : i + 1024]) for i in range(0, len(audio), 1024)])
        for variant in ("ptq", "qat"):
            path = run / "quant" / f"qmodel_{variant}.pt"
            if not path.exists():
                continue
            qm = load_qmodel(path)
            key = (rec["name"], variant)
            if key not in budget_rows:
                model = export_onnx(qm)
                fb, live = flash_bytes(model), peak_activation_bytes(model)
                row = {
                    "name": rec["name"], "variant": variant,
                    "macs": rec["budget"]["macs"], "mac_budget": MAC_BUDGET,
                    "under_mac_budget": rec["budget"]["macs"] <= MAC_BUDGET,
                    "flash_bytes": fb["total"], "flash_budget_bytes": FLASH_BUDGET_BYTES,
                    "under_flash_budget": fb["total"] <= FLASH_BUDGET_BYTES,
                    "flash_weights_int8": fb["weights_int8"], "flash_bias_int32": fb["bias_int32"],
                    "flash_scales_float32": fb["scales_float32"],
                    "flash_zero_points_int8": fb["zero_points_int8"],
                    "peak_ram_bytes": live["peak_bytes"], "ram_budget_bytes": RAM_BUDGET_BYTES,
                    "under_ram_budget": live["peak_bytes"] <= RAM_BUDGET_BYTES,
                    "peak_ram_node": live["peak_node"],
                }
                if args.latency:
                    xq = quantize_input(qm, feats[:256]).numpy()
                    lat = latency_ms(model, xq, warmup=50, timed=200)
                    row.update({f"host_latency_{k}": (f"{v:.4f}" if isinstance(v, float) else v)
                                for k, v in lat.items()})
                    row["host_cpu"] = f"{platform.machine()} {platform.processor()}".strip()
                    row["latency_note"] = "onnxruntime on the host CPU, 1 thread; MCU estimate only"
                budget_rows[key] = row
            if variant == args.confusion_variant:
                pred = torch.cat([
                    int8_forward(qm, quantize_input(qm, feats[i : i + 1024])).argmax(1)
                    for i in range(0, len(feats), 1024)
                ]).numpy()
                cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
                np.add.at(cm, (labels, pred), 1)
                conf.setdefault(rec["name"], {})[rec["seed"]] = cm

    write_csv(res / "quant.csv", sorted(quant_rows, key=lambda r: (r["name"], int(r["seed"]))))
    write_csv(res / "budget.csv", [budget_rows[k] for k in sorted(budget_rows)])
    for name, by_seed in conf.items():
        seeds = sorted(by_seed)
        stack = np.stack([by_seed[s] / by_seed[s].sum(axis=1, keepdims=True) for s in seeds])
        med = np.median(stack, axis=0)
        kw = [CLASSES.index(w) for w in TARGET_WORDS]
        pairs = []
        for a in range(len(kw)):
            for b in range(a + 1, len(kw)):
                i, j = kw[a], kw[b]
                pairs.append((float(med[i, j] + med[j, i]), CLASSES[i], CLASSES[j],
                              float(med[i, j]), float(med[j, i])))
        pairs.sort(reverse=True)
        out = {
            "name": name, "variant": args.confusion_variant, "seeds": seeds,
            "split": "test (clean)", "classes": CLASSES,
            "row_normalized_median": med.tolist(),
            "per_seed_counts": {str(s): by_seed[s].tolist() for s in seeds},
            "most_confused_keyword_pairs": [
                {"pair": [p[1], p[2]], "median_rate_sum": p[0],
                 f"{p[1]}_as_{p[2]}": p[3], f"{p[2]}_as_{p[1]}": p[4]} for p in pairs[:5]
            ],
        }
        path = res / f"confusion_{name}_{args.confusion_variant}.json"
        path.write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {path}; top pairs {[(p[1], p[2], round(p[0], 4)) for p in pairs[:2]]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
