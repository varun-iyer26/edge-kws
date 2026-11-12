"""Data pipeline checks on a synthetic mini dataset and, when present, on the real local subset.

The synthetic dataset exercises the split logic quickly and without any
download. The real-subset tests use ``data/subset`` (2,000 clips drawn from
the full dataset by ``scripts/make_subset.py``) and are skipped with a clear
message when it is absent.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from kws.cache import build_feature_cache, build_waveform_cache, load_cache
from kws.data import (
    CLASSES,
    CLIP_SAMPLES,
    HELDOUT_NOISE,
    LABEL_INDEX,
    NOISE_DIR,
    SILENCE,
    TARGET_WORDS,
    UNKNOWN,
    build_splits,
    check_split_integrity,
    load_wav_int16,
    render_split_waveforms,
    scan_dataset,
    split_labels,
)
from kws.features import FeatureConfig
from kws.utils import repo_root

SUBSET_DIR = Path(os.environ.get("KWS_SUBSET_DIR", repo_root() / "data" / "subset"))


def _write_wav(path: Path, n: int, rng: np.random.Generator, amplitude: float = 0.3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = (rng.standard_normal(n) * amplitude * 32767 / 4).clip(-32768, 32767).astype(np.int16)
    sf.write(path, x, 16000, subtype="PCM_16")


@pytest.fixture(scope="module")
def mini_root(tmp_path_factory) -> Path:
    """Four words (two targets, two others), 12 clips each, six 3 s noise files."""
    root = tmp_path_factory.mktemp("mini")
    rng = np.random.default_rng(0)
    words = ["yes", "no", "bed", "cat"]
    val_lines, test_lines = [], []
    for w in words:
        for i in range(12):
            length = 16000 if i % 4 else 12000  # a few short clips to exercise padding
            rel = f"{w}/clip{i:02d}.wav"
            _write_wav(root / rel, length, rng)
            if i in (0, 1):
                val_lines.append(rel)
            elif i in (2, 3):
                test_lines.append(rel)
    (root / "validation_list.txt").write_text("\n".join(val_lines) + "\n")
    (root / "testing_list.txt").write_text("\n".join(test_lines) + "\n")
    for name in [
        "doing_the_dishes.wav",
        "dude_miaowing.wav",
        "exercise_bike.wav",
        "pink_noise.wav",
        "running_tap.wav",
        "white_noise.wav",
    ]:
        _write_wav(root / NOISE_DIR / name, 3 * 16000, rng, amplitude=0.5)
    return root


def test_classes_are_the_twelve_class_protocol():
    assert CLASSES[:10] == TARGET_WORDS
    assert CLASSES[10] == UNKNOWN and CLASSES[11] == SILENCE
    assert LABEL_INDEX[SILENCE] == 11


def test_scan_assigns_splits_from_the_list_files(mini_root):
    clips, noise = scan_dataset(mini_root)
    assert len(clips) == 48
    assert sorted(noise) == noise and len(noise) == 6
    by_split = {}
    for c in clips:
        by_split.setdefault(c.split, []).append(c)
    assert len(by_split["validation"]) == 8
    assert len(by_split["test"]) == 8
    assert len(by_split["train"]) == 32


def test_load_wav_pads_or_truncates(mini_root):
    short = load_wav_int16(mini_root / "yes" / "clip00.wav")
    assert short.shape == (CLIP_SAMPLES,) and short.dtype == np.int16
    assert np.all(short[12000:] == 0)
    full = load_wav_int16(mini_root / "yes" / "clip01.wav")
    assert full.shape == (CLIP_SAMPLES,)


def test_build_splits_counts_and_integrity(mini_root):
    s = build_splits(mini_root, seed=3)
    check_split_integrity(s)
    assert s["heldout_noise"] == list(HELDOUT_NOISE)
    assert set(s["train_noise"]) == set(s["noise_files"]) - set(HELDOUT_NOISE)
    for split, n_keywords in (("train", 16), ("validation", 4), ("test", 4)):
        items = s["splits"][split]
        counts = s["counts"][split]
        assert sum(counts[w] for w in TARGET_WORDS) == n_keywords
        assert counts[UNKNOWN] == math.ceil(0.1 * n_keywords)
        assert counts[SILENCE] == math.ceil(0.1 * n_keywords)
        assert len(items) == sum(counts.values())
        for it in items:
            if "silence" in it:
                assert it["silence"]["noise"] in s["train_noise"]
                assert 0.0 <= it["silence"]["gain"] <= 1.0
                assert it["silence"]["offset"] >= 0


def test_build_splits_is_deterministic_in_seed(mini_root):
    a = build_splits(mini_root, seed=1)
    b = build_splits(mini_root, seed=1)
    c = build_splits(mini_root, seed=2)
    assert a == b
    assert a["splits"]["train"] != c["splits"]["train"]


def test_no_clip_in_two_splits(mini_root):
    s = build_splits(mini_root, seed=0)
    paths = [set(it["path"] for it in s["splits"][k] if "path" in it) for k in s["splits"]]
    assert not (paths[0] & paths[1]) and not (paths[0] & paths[2]) and not (paths[1] & paths[2])


def test_integrity_check_catches_duplicates(mini_root):
    s = build_splits(mini_root, seed=0)
    s["splits"]["validation"].append(dict(s["splits"]["train"][0]))
    with pytest.raises(ValueError):
        check_split_integrity(s)


def test_waveform_cache_shapes_and_silence_rendering(mini_root, tmp_path):
    s = build_splits(mini_root, seed=0)
    mm = render_split_waveforms(mini_root, s, "validation", tmp_path / "wav_validation.npy")
    labels = split_labels(s, "validation")
    assert mm.dtype == np.int16 and mm.shape == (len(labels), CLIP_SAMPLES)
    sil = np.where(labels == LABEL_INDEX[SILENCE])[0]
    assert len(sil) >= 1
    kw = np.where(labels < 10)[0]
    assert np.abs(mm[kw].astype(np.float32)).mean() > 0


def test_feature_cache_shape_dtype_and_determinism(mini_root, tmp_path):
    s = build_splits(mini_root, seed=0)
    cfg = FeatureConfig()
    hashes = []
    for run in ("a", "b"):
        out = tmp_path / run
        build_waveform_cache(mini_root, s, out, splits=("validation",))
        meta = build_feature_cache(out, cfg, splits=("validation",), batch_size=8)
        feats, labels, _ = load_cache(out, "validation")
        assert feats.dtype == np.float16
        assert feats.shape == (len(labels), *cfg.shape)
        assert meta["feature_config"]["n_mels"] == 40
        digest = hashlib.sha256(np.ascontiguousarray(feats).tobytes()).hexdigest()
        hashes.append(digest)
    assert hashes[0] == hashes[1], "two cache builds differ"


# ---------------------------------------------------------------- real subset


needs_subset = pytest.mark.skipif(
    not (SUBSET_DIR / "testing_list.txt").is_file(),
    reason=f"local subset not present at {SUBSET_DIR}; run scripts/make_subset.py and pull it",
)


@pytest.fixture(scope="module")
def subset_splits():
    return build_splits(SUBSET_DIR, seed=0)


@needs_subset
def test_subset_is_marked_as_a_subset():
    manifest = (SUBSET_DIR / "subset_manifest.json").read_text()
    assert '"subset": true' in manifest


@needs_subset
def test_subset_split_integrity_and_class_coverage(subset_splits):
    check_split_integrity(subset_splits)
    for split in ("train", "validation", "test"):
        counts = subset_splits["counts"][split]
        missing = [c for c in CLASSES if counts[c] == 0]
        assert not missing, f"{split} lacks classes {missing}"
        n_kw = sum(counts[w] for w in TARGET_WORDS)
        assert counts[UNKNOWN] == math.ceil(0.1 * n_kw)
        assert counts[SILENCE] == math.ceil(0.1 * n_kw)


@needs_subset
def test_subset_heldout_noise_absent_from_splits(subset_splits):
    for items in subset_splits["splits"].values():
        for it in items:
            if "silence" in it:
                assert it["silence"]["noise"] not in HELDOUT_NOISE


@needs_subset
def test_subset_feature_cache_is_deterministic(subset_splits, tmp_path):
    cfg = FeatureConfig()
    digests = []
    for run in ("a", "b"):
        out = tmp_path / run
        build_waveform_cache(SUBSET_DIR, subset_splits, out, splits=("test",), limit=64)
        build_feature_cache(out, cfg, splits=("test",), batch_size=32)
        feats, labels, meta = load_cache(out, "test")
        assert feats.shape == (len(labels), 98, 40) and feats.dtype == np.float16
        digests.append(hashlib.sha256(np.ascontiguousarray(feats).tobytes()).hexdigest())
    assert digests[0] == digests[1]
