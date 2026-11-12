"""End-to-end training on the synthetic mini dataset: logging, record schema, and exact resume."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from kws.cache import build_waveform_cache
from kws.configs import ablation_configs, baseline_config, get_config, sweep_configs
from kws.data import NOISE_DIR, build_splits
from kws.records import load_schema, validate_record
from kws.train import Trainer, lr_at, pick_precision, subset_indices


def _write_wav(path: Path, n: int, rng: np.random.Generator, amplitude: float = 0.3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = (rng.standard_normal(n) * amplitude * 32767 / 4).clip(-32768, 32767).astype(np.int16)
    sf.write(path, x, 16000, subtype="PCM_16")


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    root = tmp_path_factory.mktemp("mini_train")
    rng = np.random.default_rng(1)
    words = ["yes", "no", "up", "bed", "cat"]
    val, test = [], []
    for w in words:
        for i in range(16):
            rel = f"{w}/c{i:02d}.wav"
            _write_wav(root / rel, 16000, rng)
            if i < 2:
                val.append(rel)
            elif i < 4:
                test.append(rel)
    (root / "validation_list.txt").write_text("\n".join(val) + "\n")
    (root / "testing_list.txt").write_text("\n".join(test) + "\n")
    for name in [
        "doing_the_dishes.wav",
        "dude_miaowing.wav",
        "exercise_bike.wav",
        "pink_noise.wav",
        "running_tap.wav",
        "white_noise.wav",
    ]:
        _write_wav(root / NOISE_DIR / name, 3 * 16000, rng, amplitude=0.5)
    splits = build_splits(root, seed=0)
    cache = tmp_path_factory.mktemp("cache")
    build_waveform_cache(root, splits, cache)
    return root, splits, cache


def tiny_config(**model_overrides) -> dict:
    cfg = baseline_config()
    cfg["name"] = "tiny"
    cfg["model"].update({"family": "dscnn", "width": 8, "depth": 2})
    cfg["model"].update(model_overrides)
    cfg["train"].update({"epochs": 2, "batch_size": 16, "stats_clips": 32, "eval_batch_size": 32})
    return cfg


def run_trainer(mini, run_dir, epochs, seed=0, **model_overrides):
    root, splits, cache = mini
    cfg = tiny_config(**model_overrides)
    cfg["train"]["epochs"] = epochs
    t = Trainer(cfg, seed, run_dir, cache, root, splits["train_noise"], group="test", device="cpu")
    return t.run()


def test_lr_schedule_warms_up_then_anneals_to_zero():
    peak = 1e-2
    assert lr_at(0, 100, 10, peak) == pytest.approx(peak / 10)
    assert lr_at(9, 100, 10, peak) == pytest.approx(peak)
    assert lr_at(55, 100, 10, peak) == pytest.approx(peak * 0.5, rel=1e-6)
    assert lr_at(100, 100, 10, peak) == pytest.approx(0.0, abs=1e-12)


def test_config_registry_shapes():
    assert get_config("baseline")["model"]["width"] == 64
    sweep = sweep_configs()
    assert len(sweep) == 9
    abl = ablation_configs(sweep["dscnn_w24"])
    assert set(abl) == {
        "abl_depth_minus1",
        "abl_depth_plus1",
        "abl_width_16",
        "abl_width_32",
        "abl_mfcc10",
        "abl_half_second",
        "abl_no_augment",
    }
    assert abl["abl_mfcc10"]["model"]["in_bins"] == 10
    assert abl["abl_half_second"]["model"]["crop_frames"] == 48
    assert abl["abl_no_augment"]["augment"]["enabled"] is False


def test_training_writes_log_and_valid_record(mini, tmp_path):
    record = run_trainer(mini, tmp_path / "run", epochs=2)
    assert record["status"] == "complete"
    validate_record(record, load_schema())
    rows = list(csv.DictReader(open(tmp_path / "run" / "log.csv")))
    assert [int(r["epoch"]) for r in rows] == [1, 2]
    assert all(0.0 <= float(r["val_acc"]) <= 1.0 for r in rows)
    assert record["train"]["epochs_completed"] == 2
    assert record["test"]["n"] == sum(sum(r) for r in record["test"]["confusion"])
    assert (tmp_path / "run" / "best.pt").exists()
    assert record["precision_used"] == "fp32"


def test_resume_matches_uninterrupted_run(mini, tmp_path):
    full = run_trainer(mini, tmp_path / "full", epochs=2)
    # Interrupted: one epoch, then a fresh Trainer continues to two epochs.
    root, splits, cache = mini
    cfg = tiny_config()
    cfg["train"]["epochs"] = 1
    Trainer(
        cfg, 0, tmp_path / "part", cache, root, splits["train_noise"], group="test", device="cpu"
    ).run()
    (tmp_path / "part" / "record.json").unlink()  # the 1-epoch record is not the target
    # Simulate a preemption after the epoch-2 log row was written but before its
    # checkpoint was saved: the resumed run must not log epoch 2 twice.
    log = tmp_path / "part" / "log.csv"
    with open(log) as f:
        last = f.read().strip().splitlines()[-1]
    with open(log, "a") as f:
        f.write("2" + last[last.index(","):] + "\n")
    cfg["train"]["epochs"] = 2
    resumed = Trainer(
        cfg, 0, tmp_path / "part", cache, root, splits["train_noise"], group="test", device="cpu"
    ).run()
    assert resumed["train"]["sessions"] == 2
    epochs = [int(r["epoch"]) for r in csv.DictReader(open(log))]
    assert epochs == [1, 2]
    assert resumed["train"]["epochs_completed"] == 2
    a = torch.load(tmp_path / "full" / "best.pt", weights_only=False)["state_dict"]
    b = torch.load(tmp_path / "part" / "best.pt", weights_only=False)["state_dict"]
    for k in a:
        assert torch.allclose(a[k].float(), b[k].float(), atol=1e-6), k
    assert resumed["test"]["acc"] == pytest.approx(full["test"]["acc"])


def test_completed_run_is_a_noop(mini, tmp_path):
    first = run_trainer(mini, tmp_path / "once", epochs=1)
    again = run_trainer(mini, tmp_path / "once", epochs=1)
    assert json.dumps(first, sort_keys=True) == json.dumps(again, sort_keys=True)


def test_mfcc_and_crop_variants_train(mini, tmp_path):
    root, splits, cache = mini
    cfg = tiny_config(in_bins=10)
    cfg["feature"]["kind"] = "mfcc"
    cfg["train"]["epochs"] = 1
    rec = Trainer(
        cfg, 0, tmp_path / "mfcc", cache, root, splits["train_noise"], group="test", device="cpu"
    ).run()
    assert rec["status"] == "complete"
    cfg = tiny_config(crop_frames=48)
    cfg["train"]["epochs"] = 1
    rec = Trainer(
        cfg, 0, tmp_path / "crop", cache, root, splits["train_noise"], group="test", device="cpu"
    ).run()
    assert rec["budget"]["macs"] < run_trainer(mini, tmp_path / "ref", epochs=1)["budget"]["macs"]


def test_subset_indices_spread_and_precision_on_cpu():
    idx = subset_indices(10_000, 100)
    assert len(idx) == 100 and len(set(idx.tolist())) == 100
    assert idx.max() > 5_000  # not a prefix of the word-sorted cache
    assert (subset_indices(50, 100) == np.arange(50)).all()
    assert pick_precision("auto", torch.device("cpu")) == "fp32"


def test_git_commit_prefers_git_over_stale_marker(tmp_path):
    import subprocess

    from kws.utils import git_commit

    (tmp_path / ".git_commit").write_text("abc123-dirty\n")
    assert git_commit(tmp_path) == "abc123-dirty"  # cluster mirror: no .git, marker read
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", ".git_commit"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    assert git_commit(tmp_path) == head.strip()  # checkout: git wins over the marker
