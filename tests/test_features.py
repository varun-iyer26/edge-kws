"""Front-end checks: shapes, framing, filterbank sanity, determinism, and a closed-form spectrum."""

import numpy as np
import pytest
import torch

from kws.features import (
    FeatureConfig,
    FrontEnd,
    dct_matrix,
    hz_to_mel,
    mel_filterbank,
    mel_to_hz,
    pcm16_to_float,
)


def test_default_config_gives_98_by_40():
    cfg = FeatureConfig()
    assert cfg.clip_samples == 16000
    assert cfg.win_length == 480
    assert cfg.hop_length == 160
    assert cfg.shape == (98, 40)


def test_half_second_config_gives_48_frames():
    cfg = FeatureConfig(clip_seconds=0.5)
    assert cfg.shape == (48, 40)


def test_mfcc_config_gives_98_by_10():
    cfg = FeatureConfig(kind="mfcc")
    assert cfg.shape == (98, 10)


def test_forward_shapes_match_config():
    for cfg in (FeatureConfig(), FeatureConfig(kind="mfcc"), FeatureConfig(clip_seconds=0.5)):
        fe = FrontEnd(cfg)
        wav = torch.zeros(3, cfg.clip_samples)
        out = fe(wav)
        assert out.shape == (3, *cfg.shape), cfg


def test_mel_scale_roundtrip():
    f = np.array([20.0, 300.0, 1000.0, 4000.0, 7999.0])
    assert np.allclose(mel_to_hz(hz_to_mel(f)), f, rtol=1e-9)


def test_every_filter_has_support_and_peaks_at_one():
    fb = mel_filterbank(512, 40, 16000, 20.0, 4000.0)
    assert fb.shape == (40, 257)
    assert np.all(fb.max(axis=1) > 0.0), "a filter has no FFT bin under it"
    assert np.all(fb.max(axis=1) <= 1.0 + 1e-6)
    # Between the first and last filter centers, adjacent triangles sum to one.
    interior = fb.sum(axis=0)
    centers = np.linspace(hz_to_mel(20.0), hz_to_mel(4000.0), 42)[1:-1]
    lo, hi = mel_to_hz(centers[0]), mel_to_hz(centers[-1])
    freqs = np.linspace(0, 8000, 257)
    mask = (freqs > lo) & (freqs < hi)
    assert np.allclose(interior[mask], 1.0, atol=1e-5)


def test_dct_matrix_is_orthonormal_on_its_rows():
    d = dct_matrix(40, 40)
    assert np.allclose(d @ d.T, np.eye(40), atol=1e-5)
    assert dct_matrix(40, 10).shape == (10, 40)


def test_pure_tone_lands_in_the_right_mel_bin():
    cfg = FeatureConfig()
    fe = FrontEnd(cfg)
    t = torch.arange(cfg.clip_samples, dtype=torch.float32) / cfg.sample_rate
    tone = 0.5 * torch.sin(2 * torch.pi * 1000.0 * t)
    feats = fe(tone)[0]  # (98, 40)
    mean_over_time = feats.mean(dim=0)
    peak_bin = int(mean_over_time.argmax())
    centers = mel_to_hz(np.linspace(hz_to_mel(20.0), hz_to_mel(4000.0), 42)[1:-1])
    assert abs(centers[peak_bin] - 1000.0) < 120.0, centers[peak_bin]


def test_silence_gives_log_offset_floor():
    cfg = FeatureConfig()
    fe = FrontEnd(cfg)
    feats = fe(torch.zeros(1, cfg.clip_samples))
    assert torch.allclose(feats, torch.full_like(feats, float(np.log(cfg.log_offset))))


def test_frontend_is_deterministic_and_batch_consistent():
    cfg = FeatureConfig()
    fe = FrontEnd(cfg)
    g = torch.Generator().manual_seed(0)
    wav = torch.rand(4, cfg.clip_samples, generator=g) * 2 - 1
    a = fe(wav)
    b = fe(wav)
    assert torch.equal(a, b)
    single = fe(wav[2:3])
    assert torch.allclose(a[2:3], single, atol=1e-5)


def test_pcm16_scaling():
    x = np.array([-32768, 0, 32767], dtype=np.int16)
    f = pcm16_to_float(x)
    assert f.dtype == torch.float32
    assert f[0].item() == -1.0 and f[1].item() == 0.0
    assert f[2].item() == pytest.approx(32767 / 32768)


def test_partial_feature_rebuild_with_new_config_is_refused(tmp_path):
    import pytest

    from kws.cache import build_feature_cache
    from kws.features import FeatureConfig

    rng = np.random.default_rng(0)
    for split in ("train", "validation"):
        wav = rng.integers(-2000, 2000, (4, 16000), dtype=np.int16)
        np.save(tmp_path / f"wav_{split}.npy", wav)
    build_feature_cache(tmp_path, FeatureConfig(), splits=("train", "validation"))
    build_feature_cache(tmp_path, FeatureConfig(), splits=("validation",))  # same config: fine
    with pytest.raises(ValueError, match="different feature config"):
        build_feature_cache(tmp_path, FeatureConfig(kind="mfcc"), splits=("validation",))
