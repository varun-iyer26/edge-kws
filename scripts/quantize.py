#!/usr/bin/env python
"""Quantize one trained run to int8, export ONNX, and record accuracy, flash, and RAM.

Usage: quantize.py --run-dir $KWS_RUNS_DIR/baseline/baseline_s0 --cache $KWS_CACHE_DIR/logmel40
                   [--calib-clips 1000] [--qat-epochs 2] [--device cuda]

Steps: load best.pt; compute features with the run's own front end from the
int16 waveform caches; calibrate on a fixed-seed 1,000-clip subset of the
training split (clean clips, no augmentation); post-training static
quantization; evaluate the float, PyTorch int8, and onnxruntime int8 models on
the validation and test splits; optionally fine-tune with fake quantization
(QAT, clean training clips) and evaluate again. Writes model_ptq.onnx,
model_qat.onnx, and quant_record.json under <run-dir>/quant.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from kws.features import FeatureConfig, FrontEnd, pcm16_to_float
from kws.models import build_model
from kws.quant import (
    calibrate_ranges,
    export_onnx,
    flash_bytes,
    int8_forward,
    onnx_run,
    onnx_session,
    peak_activation_bytes,
    post_training_quantize,
    qat_finetune,
    quantize_input,
    save_qmodel,
    with_int8_logits_output,
)
from kws.train import subset_indices
from kws.utils import git_commit, host_context, portable_path, slurm_context


@torch.no_grad()
def features(fe: FrontEnd, wav: np.ndarray, device, batch: int = 1024) -> torch.Tensor:
    out = []
    for i in range(0, len(wav), batch):
        x = pcm16_to_float(torch.from_numpy(np.array(wav[i : i + batch]))).to(device)
        out.append(fe(x).cpu())
    return torch.cat(out)


def evaluate(qm, model, folded, feats, labels, device, batch: int = 1024) -> dict:
    """Accuracy of the float, folded float, PyTorch int8, and onnxruntime int8 models."""
    y = labels.numpy()
    sess = onnx_session(with_int8_logits_output(export_onnx(qm)))
    preds = {"float": [], "folded": [], "int8_torch": [], "int8_onnx": []}
    exact, total, maxdiff = 0, 0, 0
    with torch.no_grad():
        for i in range(0, len(feats), batch):
            f = feats[i : i + batch]
            preds["float"].append(model(f.to(device)).argmax(1).cpu().numpy())
            preds["folded"].append(folded(f).argmax(1).numpy())
            xq = quantize_input(qm, f)
            tq = int8_forward(qm, xq).numpy().astype(int)
            oq = onnx_run(sess, xq)["logits_q"].astype(int)
            preds["int8_torch"].append(tq.argmax(1))
            preds["int8_onnx"].append(oq.argmax(1))
            d = np.abs(tq - oq)
            exact += int((d == 0).sum())
            total += d.size
            maxdiff = max(maxdiff, int(d.max()))
    p = {k: np.concatenate(v) for k, v in preds.items()}
    return {
        "n": int(len(y)),
        **{f"acc_{k}": float((v == y).mean()) for k, v in p.items()},
        "onnx_vs_torch_int8": {
            "logit_exact_fraction": exact / total,
            "logit_max_abs_diff": maxdiff,
            "argmax_agreement": float((p["int8_torch"] == p["int8_onnx"]).mean()),
        },
    }


def _per_class(pred: np.ndarray, y: np.ndarray) -> dict:
    from kws.data import CLASSES

    return {c: float((pred[y == i] == i).mean()) for i, c in enumerate(CLASSES)}


def eval_only(args) -> int:
    """Score the run's float model and any int8 models on the original and corrected caches.

    Writes <out>/eval_corrected.json. Nothing is quantized or trained, and no
    existing record is modified.
    """
    from kws.quant import load_qmodel

    t0 = time.time()
    device = torch.device(args.device or "cpu")
    run = Path(args.run_dir)
    out = Path(args.out) if args.out else run / "eval_corrected"
    out.mkdir(parents=True, exist_ok=True)
    rec = json.loads((run / "record.json").read_text())
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    fe = FrontEnd(FeatureConfig.from_dict(rec["config"]["feature"])).to(device)
    qmodels = {}
    for sub in ("quant", "quant_corrected"):
        for v in ("ptq", "qat"):
            path = run / sub / f"qmodel_{v}.pt"
            if path.exists():
                qmodels[f"{sub}/{v}"] = load_qmodel(path)
    result = {"run": portable_path(run), "name": rec["name"], "seed": rec["seed"],
              "group": rec["group"], "record_test_acc": rec["test"]["acc"], "caches": {}}
    for label, cache in (("original", args.cache_original), ("corrected", args.cache)):
        result["caches"][label] = {"path": portable_path(cache)}
        for split in ("validation", "test"):
            wav = np.load(Path(cache) / f"wav_{split}.npy", mmap_mode="r")
            y = np.load(Path(cache) / f"labels_{split}.npy")
            f = features(fe, wav, device)
            with torch.no_grad():
                pred = torch.cat([model(f[i : i + 1024].to(device)).argmax(1).cpu()
                                  for i in range(0, len(f), 1024)]).numpy()
            entry = {"n": int(len(y)), "acc_float": float((pred == y).mean()),
                     "per_class_float": _per_class(pred, y)}
            for k, qm in qmodels.items():
                qp = torch.cat([int8_forward(qm, quantize_input(qm, f[i : i + 1024])).argmax(1)
                                for i in range(0, len(f), 1024)]).numpy()
                entry[f"acc_int8_{k}"] = float((qp == y).mean())
                entry[f"per_class_int8_{k}"] = _per_class(qp, y)
            result["caches"][label][split] = entry
    result["wall_time_s"] = time.time() - t0
    result["host"] = host_context()
    result["slurm"] = slurm_context()
    (out / "eval_corrected.json").write_text(json.dumps(result, indent=1) + "\n")
    o, c = result["caches"]["original"]["test"], result["caches"]["corrected"]["test"]
    print(f"{rec['name']} s{rec['seed']}: test float original {o['acc_float']:.4f} "
          f"corrected {c['acc_float']:.4f}; silence {o['per_class_float']['silence']:.4f} -> "
          f"{c['per_class_float']['silence']:.4f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--cache", required=True, help="dir with wav_<split>.npy, labels_<split>.npy")
    ap.add_argument("--calib-clips", type=int, default=1000)
    ap.add_argument("--calib-seed", type=int, default=1)
    ap.add_argument("--qat-epochs", type=int, default=0)
    ap.add_argument("--qat-lr", type=float, default=1e-4)
    ap.add_argument("--qat-batch", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval-only", action="store_true",
                    help="re-score float and existing int8 models on two caches; no quantization")
    ap.add_argument("--cache-original", default=None, help="with --eval-only: the original cache")
    args = ap.parse_args()
    if args.eval_only:
        return eval_only(args)
    t0 = time.time()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run = Path(args.run_dir)
    out = Path(args.out) if args.out else run / "quant"
    out.mkdir(parents=True, exist_ok=True)
    rec = json.loads((run / "record.json").read_text())
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    fe = FrontEnd(FeatureConfig.from_dict(rec["config"]["feature"])).to(device)
    cache = Path(args.cache)

    wav_train = np.load(cache / "wav_train.npy", mmap_mode="r")
    calib_idx = subset_indices(len(wav_train), args.calib_clips, seed=args.calib_seed)
    calib = features(fe, wav_train[calib_idx], device)
    calib_batches = [calib[i : i + 256] for i in range(0, len(calib), 256)]
    qm, folded = post_training_quantize(model, calib_batches)
    save_qmodel(qm, out / "qmodel_ptq.pt")
    onnx_ptq = export_onnx(qm, out / "model_ptq.onnx")
    model = model.to(device)
    evals = {}
    for split in ("validation", "test"):
        f = features(fe, np.load(cache / f"wav_{split}.npy", mmap_mode="r"), device)
        y = torch.from_numpy(np.load(cache / f"labels_{split}.npy"))
        evals[split] = (f, y)
    result = {
        "run": portable_path(run),
        "record_test_acc_float": rec["test"]["acc"],
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "host": host_context(),
        "slurm": slurm_context(),
        "scheme": "int8; per-channel symmetric weights; per-tensor affine activations; "
        "BN folded; int32 bias; onnxruntime requantization",
        "calibration": {"split": "train", "clips": int(len(calib_idx)), "seed": args.calib_seed},
        "flash_bytes": flash_bytes(onnx_ptq),
        "peak_activation": {
            k: v for k, v in peak_activation_bytes(onnx_ptq).items() if k != "tensor_bytes"
        },
        "ptq": {s: evaluate(qm, model, folded, f, y, device) for s, (f, y) in evals.items()},
    }
    if args.qat_epochs > 0:
        wav_lab = torch.from_numpy(np.load(cache / "labels_train.npy"))
        n = len(wav_train)
        steps = (n + args.qat_batch - 1) // args.qat_batch

        def batches(epoch):
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(10_000 + epoch))
            for i in range(0, n, args.qat_batch):
                idx = np.sort(perm[i : i + args.qat_batch].numpy())
                yield features(fe, wav_train[idx], device), wav_lab[idx]

        ranges = calibrate_ranges(folded, calib_batches)
        tq = time.time()
        qat_qm, log = qat_finetune(
            folded, ranges, batches, args.qat_epochs, lr=args.qat_lr, device=device,
            steps_per_epoch=steps,
        )
        save_qmodel(qat_qm, out / "qmodel_qat.pt")
        onnx_qat = export_onnx(qat_qm, out / "model_qat.onnx")
        result["qat"] = {
            "epochs": args.qat_epochs,
            "lr": args.qat_lr,
            "data": "clean training clips, no augmentation",
            "log": log,
            "time_s": time.time() - tq,
            "flash_bytes": flash_bytes(onnx_qat),
            **{s: evaluate(qat_qm, model, folded, f, y, device) for s, (f, y) in evals.items()},
        }
    result["wall_time_s"] = time.time() - t0
    (out / "quant_record.json").write_text(json.dumps(result, indent=1) + "\n")
    t = result["ptq"]["test"]
    print(
        f"test acc float {t['acc_float']:.4f} int8 torch {t['acc_int8_torch']:.4f} "
        f"onnx {t['acc_int8_onnx']:.4f}; flash {result['flash_bytes']['total']} B; "
        f"peak RAM {result['peak_activation']['peak_bytes']} B"
    )
    if "qat" in result:
        print(f"QAT test acc int8 {result['qat']['test']['acc_int8_torch']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
