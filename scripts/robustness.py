#!/usr/bin/env python
"""Int8 accuracy on the test set with held-out background noise at fixed SNRs.

Usage: robustness.py --runs <run-dir> [<run-dir> ...] --variants ptq qat
                     --cache $KWS_CACHE_DIR/logmel40 --data-root <dataset root>
                     --out results/robustness.csv

Added noise comes only from the two held-out recordings (kws.data.HELDOUT_NOISE),
which no training, validation, or clean-test clip uses. The base audio of the
test silence clips is not held out: they are renderings of the training noise
recordings (see NOTES.md, silence leakage), so silence rows measure added
held-out noise on top of near-duplicates of training audio. Each test clip gets one
noise segment, chosen by a fixed-seed generator (file uniform over the two,
offset uniform within it) that does not depend on the model or the SNR, so
every model and SNR sees the same noise and comparisons are paired.

SNR is a power ratio: noise is scaled so that 20 log10(rms_speech / rms_noise),
which equals 10 log10 of the power ratio, is exactly the target. The speech
level is the clip's own RMS for keyword and unknown clips. Silence clips have no
speech, so their reference level is the median RMS of the test keyword clips:
at "5 dB" a silence clip receives the same absolute noise level a median
keyword clip receives. Any non-silence clip below 1e-4 RMS uses the same
reference. Mixed waveforms are clipped to [-1, 1] as a recording would be.

The int8 PyTorch path is used; tests/test_quant.py checks it against
onnxruntime bit for bit. Output: one row per (run, variant, SNR) with overall,
keyword-only, and per-class accuracy (silence and unknown included).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from kws.augment import mix_at_snr
from kws.data import CLASSES, HELDOUT_NOISE, SILENCE, TARGET_WORDS, load_noise_files
from kws.features import FeatureConfig, FrontEnd, pcm16_to_float
from kws.quant import int8_forward, load_qmodel, quantize_input
from kws.utils import portable_path

MIN_RMS = 1e-4


def heldout_segments(root: Path, n: int, clip: int, seed: int) -> tuple[np.ndarray, list[str]]:
    """``n`` one-clip segments from the held-out recordings, fixed by ``seed``."""
    files = load_noise_files(root, list(HELDOUT_NOISE))
    names = sorted(files)
    rng = np.random.default_rng(seed)
    which = rng.integers(len(names), size=n)
    out = np.empty((n, clip), dtype=np.float32)
    for i, k in enumerate(which):
        x = files[names[k]]
        off = int(rng.integers(0, len(x) - clip + 1))
        out[i] = x[off : off + clip]
    return out, [names[k] for k in which]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["ptq", "qat"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--snrs", nargs="+", default=["clean", "10", "5", "0"])
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--quant-subdir", default="quant", help="where qmodel_<variant>.pt lives")
    args = ap.parse_args()

    cache = Path(args.cache)
    wav = np.load(cache / "wav_test.npy", mmap_mode="r")
    labels = np.load(cache / "labels_test.npy")
    n, clip = wav.shape
    speech = pcm16_to_float(torch.from_numpy(np.array(wav)))
    noise, noise_names = heldout_segments(Path(args.data_root), n, clip, args.noise_seed)
    noise_t = torch.from_numpy(noise)
    rms = speech.square().mean(dim=1).sqrt()
    keyword = torch.from_numpy(np.isin(labels, [CLASSES.index(w) for w in TARGET_WORDS]))
    ref_level = float(rms[keyword].median())
    use_ref = torch.from_numpy(labels == CLASSES.index(SILENCE)) | (rms < MIN_RMS)
    ref = torch.where(use_ref, torch.full_like(rms, ref_level), rms)

    # Clipping to [-1, 1] after mixing lowers the realized SNR on loud clips; record how much.
    realized = {}
    for snr in args.snrs:
        if snr == "clean":
            continue
        rms_n = noise_t.square().mean(dim=1).sqrt().clamp_min(1e-8)
        g = ref / (rms_n * 10.0 ** (float(snr) / 20.0))
        unclipped = speech + g[:, None] * noise_t
        clipped = (unclipped.abs() > 1.0).any(dim=1)
        mixed = unclipped.clamp(-1.0, 1.0)
        n_real = (mixed - speech).square().mean(dim=1).sqrt().clamp_min(1e-12)
        ok = ~use_ref
        r = 20 * torch.log10(rms[ok] / n_real[ok])
        realized[snr] = {"clips_with_clipping": int(clipped.sum()),
                         "median_realized_snr_db_nonsilence": float(r.median()),
                         "min_realized_snr_db_nonsilence": float(r.min())}
    feats_by_cfg: dict[str, dict[str, torch.Tensor]] = {}
    rows = []
    for run in map(Path, args.runs):
        rec = json.loads((run / "record.json").read_text())
        fcfg = rec["config"]["feature"]
        key = json.dumps(fcfg, sort_keys=True)
        if key not in feats_by_cfg:
            fe = FrontEnd(FeatureConfig.from_dict(fcfg))
            feats_by_cfg[key] = {}
            for snr in args.snrs:
                x = speech if snr == "clean" else mix_at_snr(speech, noise_t, float(snr), ref)
                with torch.no_grad():
                    feats_by_cfg[key][snr] = torch.cat(
                        [fe(x[i : i + args.batch]) for i in range(0, n, args.batch)]
                    )
        for variant in args.variants:
            qpath = run / args.quant_subdir / f"qmodel_{variant}.pt"
            if not qpath.exists():
                print(f"skip {qpath}: not found", file=sys.stderr)
                continue
            qm = load_qmodel(qpath)
            for snr in args.snrs:
                f = feats_by_cfg[key][snr]
                pred = torch.cat(
                    [int8_forward(qm, quantize_input(qm, f[i : i + args.batch])).argmax(1)
                     for i in range(0, n, args.batch)]
                ).numpy()
                ok = pred == labels
                row = {
                    "name": rec["name"], "seed": rec["seed"], "group": rec["group"],
                    "variant": variant, "snr_db": snr, "n": n,
                    "acc": f"{ok.mean():.6f}",
                    "acc_keywords": f"{ok[keyword.numpy()].mean():.6f}",
                }
                for i, c in enumerate(CLASSES):
                    row[f"acc_{c}"] = f"{ok[labels == i].mean():.6f}"
                rows.append(row)
                print(f"{rec['name']} s{rec['seed']} {variant} {snr:>5}: acc {ok.mean():.4f} "
                      f"silence {float(row['acc_silence']):.4f} "
                      f"unknown {float(row['acc_unknown']):.4f}")
    rows.sort(key=lambda r: (r["name"], r["variant"], int(r["seed"]),
                             -1 if r["snr_db"] == "clean" else -float(r["snr_db"])))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {
        "noise_files": list(HELDOUT_NOISE),
        "noise_seed": args.noise_seed,
        "segments_per_file": {k: noise_names.count(k) for k in HELDOUT_NOISE},
        "silence_reference_rms": ref_level,
        "clips_using_reference": int(use_ref.sum()),
        "snr_definition": "20*log10(rms_speech/rms_noise) = 10*log10 power ratio",
        "cache": portable_path(cache),
        "quant_subdir": args.quant_subdir,
        "realized": realized,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {out} ({len(rows)} rows) and {out.with_suffix('.meta.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
