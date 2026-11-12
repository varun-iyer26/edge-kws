#!/usr/bin/env python
"""Live keyword spotting from the microphone with the int8 ONNX model.

Usage: demo_mic.py --onnx <run>/quant/model_ptq.onnx --record <run>/record.json
                   [--seconds 20] [--log results/demo_log.txt] [--trace results/demo_trace.csv]
       demo_mic.py ... --replay <file.wav>      # same pipeline, audio from a file

Pipeline: a 16 kHz mono input stream writes into a one-second ring buffer.
Every 100 ms the most recent second is copied out, passed through the same
front end the model was trained with (kws.features.FrontEnd, configured from
the run record), quantized to the int8 graph input with the parameters stored
in the ONNX metadata (kws.quant.quantize_features, the function the tests
check), and run through onnxruntime on one thread. Class posteriors are the
softmax of the dequantized logits, averaged over the last ``--smooth`` hops
(default 5, so 500 ms). A keyword is reported when its smoothed posterior is
the largest, exceeds ``--threshold``, and the same keyword was not reported in
the last ``--refractory`` seconds. Silence and unknown are never reported.

With --replay the file is fed through the same ring buffer in 100 ms chunks at
the same cadence, so the identical code path can be checked without a
microphone. The log states which source was used. If the microphone cannot be
opened, or delivers only zeros (macOS returns silence when access is denied),
the log records that and the script exits with code 3.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from kws.data import CLASSES, SILENCE, TARGET_WORDS, UNKNOWN, load_wav_int16
from kws.features import FeatureConfig, FrontEnd
from kws.quant import input_spec_from_onnx, quantize_features
from kws.utils import portable_path

RATE = 16000
HOP = RATE // 10  # 100 ms


class Ring:
    """Fixed-length float32 ring buffer; writers append, readers copy the latest window."""

    def __init__(self, n: int):
        self.buf = np.zeros(n, dtype=np.float32)
        self.pos = 0
        self.total = 0
        self.lock = threading.Lock()

    def write(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32).ravel()[-len(self.buf):]
        with self.lock:
            end = self.pos + len(x)
            if end <= len(self.buf):
                self.buf[self.pos:end] = x
            else:
                k = len(self.buf) - self.pos
                self.buf[self.pos:] = x[:k]
                self.buf[: len(x) - k] = x[k:]
            self.pos = end % len(self.buf)
            self.total += len(x)

    def latest(self) -> np.ndarray:
        with self.lock:
            return np.concatenate([self.buf[self.pos:], self.buf[: self.pos]])


class Spotter:
    def __init__(self, args):
        import onnx
        import onnxruntime as ort

        model = onnx.load(args.onnx)
        self.spec = input_spec_from_onnx(model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model.SerializeToString(), opts,
                                         providers=["CPUExecutionProvider"])
        rec = json.loads(Path(args.record).read_text())
        self.fe = FrontEnd(FeatureConfig.from_dict(rec["config"]["feature"]))
        self.name = f"{rec['name']} seed {rec['seed']}"
        self.history: deque[np.ndarray] = deque(maxlen=args.smooth)
        self.args = args
        self.last_fire: dict[str, float] = {}
        self.keyword_idx = [CLASSES.index(w) for w in TARGET_WORDS]

    @torch.no_grad()
    def step(self, window: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, str | None]:
        feats = self.fe(torch.from_numpy(window)[None])
        xq = quantize_features(feats, **self.spec).numpy()
        logits = self.sess.run(None, {"x_q": xq})[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        self.history.append(p)
        smooth = np.mean(self.history, axis=0)
        top = int(smooth.argmax())
        word = CLASSES[top]
        fired = None
        if (word not in (SILENCE, UNKNOWN) and smooth[top] >= self.args.threshold
                and t - self.last_fire.get(word, -1e9) >= self.args.refractory):
            self.last_fire[word] = t
            fired = word
        return p, smooth, fired


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--refractory", type=float, default=1.0)
    ap.add_argument("--replay", default=None, help="feed this wav file instead of the microphone")
    ap.add_argument("--log", default="results/demo_log.txt")
    ap.add_argument("--trace", default="results/demo_trace.csv")
    args = ap.parse_args()

    spotter = Spotter(args)
    ring = Ring(RATE)
    lines: list[str] = []

    def say(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    say(f"edge-kws microphone demo, {started}")
    say(f"model {spotter.name}: {args.onnx}")
    say(f"int8 ONNX, onnxruntime 1 thread; hop 100 ms; window 1.0 s; smoothing {args.smooth} hops; "
        f"threshold {args.threshold}; refractory {args.refractory} s")

    stream = None
    replay = None
    if args.replay:
        replay = load_wav_int16(args.replay, n_samples=None).astype(np.float32) / 32768.0
        args.seconds = min(args.seconds, len(replay) / RATE)
        say(f"source: FILE REPLAY of {portable_path(args.replay)} ({len(replay) / RATE:.1f} s), "
            "not a microphone")
    else:
        import sounddevice as sd

        try:
            dev = sd.query_devices(kind="input")
            stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=HOP,
                                    callback=lambda data, frames, t, status: ring.write(data[:, 0]))
            stream.start()
            say(f"source: microphone '{dev['name']}' at {RATE} Hz")
        except Exception as exc:  # no device, or access refused
            say(f"MICROPHONE UNAVAILABLE: {type(exc).__name__}: {exc}")
            Path(args.log).write_text("\n".join(lines) + "\n")
            return 3

    trace_rows = []
    peak = 0.0
    lat = []
    t0 = time.perf_counter()
    hop_i = 0
    try:
        while True:
            t_target = t0 + (hop_i + 1) * 0.1
            if replay is not None:
                chunk = replay[hop_i * HOP:(hop_i + 1) * HOP]
                if len(chunk) == 0:
                    break
                ring.write(chunk)
            delay = t_target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            t = (hop_i + 1) * 0.1
            window = ring.latest()
            peak = max(peak, float(np.abs(window).max()))
            s0 = time.perf_counter()
            p, smooth, fired = spotter.step(window, t)
            lat.append((time.perf_counter() - s0) * 1e3)
            top = int(smooth.argmax())
            rms = float(np.sqrt(np.mean(window ** 2)))
            trace_rows.append({"t_s": f"{t:.1f}", "rms": f"{rms:.5f}",
                               "top": CLASSES[top], "top_smoothed": f"{smooth[top]:.4f}",
                               **{f"p_{c}": f"{smooth[i]:.4f}" for i, c in enumerate(CLASSES)}})
            if fired:
                say(f"[{t:5.1f} s] DETECTED '{fired}'  smoothed score {smooth[top]:.3f}  "
                    f"(raw {p[top]:.3f})")
            hop_i += 1
            if t >= args.seconds:
                break
    finally:
        if stream is not None:
            stream.stop()
            stream.close()

    lat = np.array(lat)
    say(f"ran {hop_i} hops over {args.seconds:.1f} s; per-hop front end and inference, this host: "
        f"p50 {np.percentile(lat, 50):.2f} ms, max {lat.max():.2f} ms")
    if replay is None and peak == 0.0:
        say("MICROPHONE DELIVERED ONLY ZEROS: access was most likely refused by the operating "
            "system (on macOS, Privacy and Security > Microphone for the host application)")
        status = 3
    else:
        status = 0
        n_det = sum("DETECTED" in ln for ln in lines)
        say(f"peak input amplitude {peak:.4f}; {n_det} detections")
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).write_text("\n".join(lines) + "\n")
    with open(args.trace, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(trace_rows[0]))
        w.writeheader()
        w.writerows(trace_rows)
    print(f"wrote {args.log} and {args.trace}")
    return status


if __name__ == "__main__":
    sys.exit(main())
