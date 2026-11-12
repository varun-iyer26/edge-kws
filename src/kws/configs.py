"""Named training configurations: the baseline, the sweep grid, and the ablations.

A configuration is a plain dictionary with four parts: ``model``
(:class:`kws.models.ModelConfig` fields), ``feature``
(:class:`kws.features.FeatureConfig` fields), ``augment``
(:class:`kws.augment.AugmentConfig` fields), and ``train`` (optimizer and
schedule). The run record stores the whole dictionary and its hash.
"""

from __future__ import annotations

import copy

from kws.augment import AugmentConfig
from kws.features import FeatureConfig
from kws.models import ModelConfig

TRAIN_DEFAULTS = {
    "epochs": 30,
    "batch_size": 256,
    "lr": 3e-3,
    "weight_decay": 1e-2,
    "warmup_epochs": 2.0,
    "label_smoothing": 0.1,
    "grad_clip": 5.0,
    "precision": "auto",
    "eval_batch_size": 1024,
    "stats_clips": None,  # None: every training clip (D1.4)
}

SWEEP_WIDTHS = {"dscnn": (16, 24, 32), "cnn2d": (12, 16, 24), "tcn": (32, 48, 64)}
SWEEP_DEPTHS = {"dscnn": 4, "cnn2d": 3, "tcn": 4}


def _base(model: ModelConfig, feature: FeatureConfig, augment: AugmentConfig, name: str) -> dict:
    return {
        "name": name,
        "model": model.to_dict(),
        "feature": feature.to_dict(),
        "augment": augment.__dict__.copy(),
        "train": copy.deepcopy(TRAIN_DEFAULTS),
    }


def baseline_config() -> dict:
    """DS-CNN at the published small size (64 channels, four blocks) on 98 x 40 log-mel."""
    return _base(
        ModelConfig(family="dscnn", width=64, depth=4), FeatureConfig(), AugmentConfig(), "baseline"
    )


def sweep_configs() -> dict[str, dict]:
    out = {}
    for family, widths in SWEEP_WIDTHS.items():
        for w in widths:
            name = f"{family}_w{w}"
            out[name] = _base(
                ModelConfig(family=family, width=w, depth=SWEEP_DEPTHS[family]),
                FeatureConfig(),
                AugmentConfig(),
                name,
            )
    return out


def ablation_configs(base: dict) -> dict[str, dict]:
    """One factor at a time from ``base``: depth, width, MFCC-10, 0.5 s input, no augmentation."""
    family = base["model"]["family"]
    width = base["model"]["width"]
    depth = base["model"]["depth"]
    widths = SWEEP_WIDTHS[family]
    out = {}

    def variant(name: str) -> dict:
        v = copy.deepcopy(base)
        v["name"] = name
        return v

    v = variant("abl_depth_minus1")
    v["model"]["depth"] = depth - 1
    out[v["name"]] = v
    v = variant("abl_depth_plus1")
    v["model"]["depth"] = depth + 1
    out[v["name"]] = v

    smaller = [w for w in widths if w < width]
    larger = [w for w in widths if w > width]
    if smaller:
        v = variant(f"abl_width_{smaller[-1]}")
        v["model"]["width"] = smaller[-1]
        out[v["name"]] = v
    if larger:
        v = variant(f"abl_width_{larger[0]}")
        v["model"]["width"] = larger[0]
        out[v["name"]] = v

    v = variant("abl_mfcc10")
    v["feature"]["kind"] = "mfcc"
    v["model"]["in_bins"] = FeatureConfig(kind="mfcc").n_features
    out[v["name"]] = v

    v = variant("abl_half_second")
    v["model"]["crop_frames"] = FeatureConfig(clip_seconds=0.5).n_frames
    out[v["name"]] = v

    v = variant("abl_no_augment")
    v["augment"]["enabled"] = False
    out[v["name"]] = v
    return out


def get_config(name: str) -> dict:
    if name == "baseline":
        return baseline_config()
    sweep = sweep_configs()
    if name in sweep:
        return sweep[name]
    raise KeyError(f"unknown config {name!r}; known: baseline, {', '.join(sweep)}")
