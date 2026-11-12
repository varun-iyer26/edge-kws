"""Waveform and feature caches on disk.

Layout of a cache directory::

    wav_<split>.npy     int16   (clips, 16000)   memory-mapped waveforms
    labels_<split>.npy  int64   (clips,)         class indices
    feat_<split>.npy    float16 (clips, frames, bins) clean features
    meta.json           feature config, shapes, training-set statistics, hashes

Features are computed from the waveform cache by :class:`kws.features.FrontEnd`
in float32 and stored as float16. Training reads the waveforms and recomputes
augmented features on the fly; evaluation, calibration, and the tests read the
float16 features.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from kws.data import CLIP_SAMPLES, SPLITS, render_split_waveforms, save_json, split_labels
from kws.features import FeatureConfig, FrontEnd, pcm16_to_float


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def build_waveform_cache(
    root: str | Path,
    split_def: dict,
    out_dir: str | Path,
    splits: tuple[str, ...] = SPLITS,
    limit: int | None = None,
) -> dict:
    """Render ``wav_<split>.npy`` and ``labels_<split>.npy`` for each requested split.

    ``split_def`` is the dictionary from :func:`kws.data.build_splits`.
    ``limit`` keeps only the first N items of each split, for tests.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for split in splits:
        sub = split_def
        if limit is not None:
            sub = dict(split_def)
            sub["splits"] = {split: split_def["splits"][split][:limit]}
        mm = render_split_waveforms(root, sub, split, out_dir / f"wav_{split}.npy")
        labels = split_labels(sub, split)
        np.save(out_dir / f"labels_{split}.npy", labels)
        info[split] = {"clips": int(mm.shape[0]), "wav_sha256": _sha256_array(mm)}
        del mm
    return info


@torch.no_grad()
def build_feature_cache(
    cache_dir: str | Path,
    cfg: FeatureConfig,
    splits: tuple[str, ...] = SPLITS,
    batch_size: int = 512,
    device: str = "cpu",
) -> dict:
    """Compute clean features for each split from its waveform cache and write ``meta.json``."""
    cache_dir = Path(cache_dir)
    fe = FrontEnd(cfg).to(device)
    meta = {"feature_config": cfg.to_dict(), "clip_samples": CLIP_SAMPLES, "splits": {}}
    for split in splits:
        wav = np.load(cache_dir / f"wav_{split}.npy", mmap_mode="r")
        n = wav.shape[0]
        out = np.lib.format.open_memmap(
            cache_dir / f"feat_{split}.npy", mode="w+", dtype=np.float16, shape=(n, *cfg.shape)
        )
        total = 0.0
        total_sq = 0.0
        count = 0
        for start in range(0, n, batch_size):
            x = pcm16_to_float(np.asarray(wav[start : start + batch_size])).to(device)
            f = fe(x)
            if split == "train":
                total += float(f.double().sum())
                total_sq += float(f.double().square().sum())
                count += f.numel()
            out[start : start + batch_size] = f.cpu().numpy().astype(np.float16)
        out.flush()
        entry = {"clips": int(n), "shape": list(cfg.shape), "feat_sha256": _sha256_array(out)}
        if split == "train" and count:
            mean = total / count
            var = total_sq / count - mean * mean
            entry["mean"] = mean
            entry["std"] = float(np.sqrt(max(var, 0.0)))
        meta["splits"][split] = entry
        del out
    if "train" in meta["splits"] and "mean" in meta["splits"]["train"]:
        meta["train_mean"] = meta["splits"]["train"]["mean"]
        meta["train_std"] = meta["splits"]["train"]["std"]
    meta_path = cache_dir / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        stale = set(old.get("splits", {})) - set(meta["splits"])
        if old.get("feature_config") != meta["feature_config"] and stale:
            raise ValueError(
                f"{cache_dir} holds splits {sorted(stale)} built with a different feature "
                "config; rebuild every split together or use a new cache directory"
            )
        old_splits = old.get("splits", {})
        old_splits.update(meta["splits"])
        old.update({k: v for k, v in meta.items() if k != "splits"})
        old["splits"] = old_splits
        meta = old
    save_json(meta, meta_path)
    return meta


def load_cache(cache_dir: str | Path, split: str) -> tuple[np.memmap, np.ndarray, dict]:
    """Memory-mapped features, labels, and the cache metadata for one split."""
    cache_dir = Path(cache_dir)
    feats = np.load(cache_dir / f"feat_{split}.npy", mmap_mode="r")
    labels = np.load(cache_dir / f"labels_{split}.npy")
    meta = json.loads((cache_dir / "meta.json").read_text())
    return feats, labels, meta


def load_waveforms(cache_dir: str | Path, split: str) -> tuple[np.memmap, np.ndarray]:
    cache_dir = Path(cache_dir)
    wav = np.load(cache_dir / f"wav_{split}.npy", mmap_mode="r")
    labels = np.load(cache_dir / f"labels_{split}.npy")
    return wav, labels
