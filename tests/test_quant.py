"""Int8 path: ONNX against the PyTorch integer path, accounting, and QAT conversion.

The clips are real Speech Commands clips from the local 2,000-clip subset when it
is present; otherwise the module falls back to synthetic noise-plus-tone clips,
which exercise the arithmetic but say nothing about accuracy. The models are
untrained with randomized BatchNorm statistics, so folding and requantization
are exercised with non-trivial scales; accuracy on a trained checkpoint is
measured by scripts/quantize.py, not here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from kws.budget import measure
from kws.data import load_wav_int16
from kws.features import FeatureConfig, FrontEnd, pcm16_to_float
from kws.models import ModelConfig, build_model, fold_batchnorm
from kws.quant import (
    FakeQuantNet,
    affine_qparams,
    export_onnx,
    flash_bytes,
    int8_forward,
    onnx_run,
    onnx_session,
    peak_activation_bytes,
    post_training_quantize,
    qat_finetune,
    quantize_input,
    quantize_weight,
    with_int8_logits_output,
)

ROOT = Path(__file__).resolve().parents[1]
SUBSET = ROOT / "data" / "subset"
N_COMPARE = 100


@pytest.fixture(scope="module")
def clips() -> tuple[torch.Tensor, str]:
    """(300, 98, 40) features: real subset clips if present, else labeled synthetic ones."""
    fe = FrontEnd(FeatureConfig())
    wavs = sorted(SUBSET.glob("*/*.wav")) if SUBSET.is_dir() else []
    wavs = [w for w in wavs if not w.parent.name.startswith("_")]
    if len(wavs) >= 300:
        idx = np.random.default_rng(0).choice(len(wavs), 300, replace=False)
        audio = np.stack([load_wav_int16(wavs[i]) for i in sorted(idx)])
        source = "real subset clips"
    else:
        rng = np.random.default_rng(0)
        t = np.arange(16000) / 16000
        tones = np.sin(2 * np.pi * rng.uniform(200, 3000, (300, 1)) * t)
        audio = (3000 * tones + 800 * rng.standard_normal((300, 16000))).astype(np.int16)
        source = "SYNTHETIC noise-plus-tone clips"
    with torch.no_grad():
        feats = fe(pcm16_to_float(torch.from_numpy(audio)))
    return feats, source


def make_model(family: str, width: int, feats: torch.Tensor, seed: int = 0):
    torch.manual_seed(seed)
    cfg = ModelConfig(
        family=family, width=width, depth=4,
        feature_mean=float(feats.mean()), feature_std=float(feats.std()),
    )
    model = build_model(cfg).eval()
    g = torch.Generator().manual_seed(seed)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            n = m.num_features
            m.running_mean.copy_(0.2 * torch.randn(n, generator=g))
            m.running_var.copy_(0.5 + torch.rand(n, generator=g))
            m.weight.data.copy_(0.8 + 0.4 * torch.rand(n, generator=g))
            m.bias.data.copy_(0.1 * torch.randn(n, generator=g))
    return model


def ptq(model, feats):
    calib = [feats[100:300][i : i + 50] for i in range(0, 200, 50)]  # disjoint from compare set
    return post_training_quantize(model, calib)


def compare(qm, feats) -> dict:
    xq = quantize_input(qm, feats[:N_COMPARE])
    torch_q = int8_forward(qm, xq).numpy().astype(int)
    sess = onnx_session(with_int8_logits_output(export_onnx(qm)))
    onnx_q = onnx_run(sess, xq)["logits_q"].astype(int)
    diff = np.abs(torch_q - onnx_q)
    return {
        "exact_fraction": float((diff == 0).mean()),
        "max_abs_diff": int(diff.max()),
        "argmax_agreement": float((torch_q.argmax(1) == onnx_q.argmax(1)).mean()),
    }


def test_weight_quantization_error_is_within_half_a_step():
    w = torch.randn(8, 3, 3, 3)
    q, s = quantize_weight(w)
    assert q.dtype == torch.int8 and int(q.abs().max()) <= 127
    err = (w - q.float() * s.view(-1, 1, 1, 1)).abs()
    assert bool((err <= s.view(-1, 1, 1, 1) / 2 + 1e-7).all())


def test_post_relu_range_uses_zero_point_minus_128():
    scale, zp = affine_qparams(0.0, 5.1)
    assert zp == -128 and scale == pytest.approx(5.1 / 255, rel=1e-6)
    scale, zp = affine_qparams(-1.0, 3.0)
    assert (-128 - zp) * scale == pytest.approx(-1.0, abs=scale)  # range ends land on int8 ends
    assert (127 - zp) * scale == pytest.approx(3.0, abs=scale)


@pytest.mark.parametrize("family,width", [("dscnn", 16), ("tcn", 32)])
def test_onnx_matches_pytorch_int8_on_100_clips(clips, family, width):
    feats, source = clips
    qm, folded = ptq(make_model(family, width, feats), feats)
    stats = compare(qm, feats)
    print(f"{family} w{width} on {N_COMPARE} {source}: {stats}")
    assert stats["exact_fraction"] >= 0.98
    assert stats["max_abs_diff"] <= 2
    assert stats["argmax_agreement"] >= 0.99


@pytest.mark.parametrize("family,width", [("dscnn", 16), ("tcn", 32)])
def test_int8_logits_track_the_float_model(clips, family, width):
    feats, _ = clips
    model = make_model(family, width, feats)
    qm, folded = ptq(model, feats)
    with torch.no_grad():
        ref = folded(feats[:N_COMPARE])
        unfolded = model(feats[:N_COMPARE])
    assert torch.allclose(ref, unfolded, atol=1e-4)  # BN folding is exact to float32 rounding
    q = int8_forward(qm, quantize_input(qm, feats[:N_COMPARE])).float()
    deq = (q - qm.logits_zp) * qm.logits_scale
    cos = torch.nn.functional.cosine_similarity(deq.flatten(), ref.flatten(), dim=0)
    assert float(cos) > 0.98


def test_flash_is_initializer_bytes_and_matches_a_hand_count(clips):
    feats, _ = clips
    model = make_model("dscnn", 16, feats)
    qm, _ = ptq(model, feats)
    fb = flash_bytes(export_onnx(qm))
    budget = measure(model, torch.zeros(1, 98, 40))
    channels = sum(layer.out_channels for layer in budget.layers)  # 16 * 9 + 12 = 156
    activations = 1 + len(qm.convs) + 2  # input, each conv output, pool, logits
    assert fb["weights_int8"] == budget.weights_folded == 2432
    assert fb["bias_int32"] == 4 * channels
    assert fb["scales_float32"] == 4 * (channels + activations)
    assert fb["zero_points_int8"] == channels + activations
    per_channel = 4 + 4 + 1  # int32 bias, float32 scale, int8 zero point
    assert fb["total"] == 2432 + per_channel * channels + 5 * activations


@pytest.mark.parametrize("family,width", [("dscnn", 16), ("tcn", 32)])
def test_liveness_peak_equals_largest_layer_input_plus_output(clips, family, width):
    feats, _ = clips
    model = make_model(family, width, feats)
    qm, _ = ptq(model, feats)
    live = peak_activation_bytes(export_onnx(qm))
    static = measure(model, torch.zeros(1, 98, 40)).peak_activation_bytes_est
    assert live["peak_bytes"] == static  # 19,680 bytes for dscnn w16, 5,488 for tcn w32
    assert live["peak_node"].startswith("conv")


def test_qat_finetune_converts_and_exports_consistently(clips):
    feats, _ = clips
    model = make_model("dscnn", 16, feats)
    labels = torch.arange(len(feats)) % 12
    folded = fold_batchnorm(model)
    from kws.quant import calibrate_ranges

    ranges = calibrate_ranges(folded, [feats[100:300]])

    def batches(epoch):
        g = torch.Generator().manual_seed(epoch)
        perm = 100 + torch.randperm(200, generator=g)
        for i in range(0, 200, 50):
            yield feats[perm[i : i + 50]], labels[perm[i : i + 50]]

    qm, log = qat_finetune(folded, ranges, batches, epochs=2, lr=1e-3, steps_per_epoch=4)
    assert len(log) == 2 and all(np.isfinite(r["train_loss"]) for r in log)
    stats = compare(qm, feats)
    assert stats["exact_fraction"] >= 0.98 and stats["argmax_agreement"] >= 0.99
    # Before fine-tuning, the fake-quant network in eval mode computes what the
    # PTQ int8 model computes, up to bias rounding and float requantization.
    fq = FakeQuantNet(folded, ranges).eval()
    ptq_qm = fq.to_qmodel()
    with torch.no_grad():
        fake = fq(feats[:N_COMPARE])
    real = int8_forward(ptq_qm, quantize_input(ptq_qm, feats[:N_COMPARE])).float()
    real = (real - ptq_qm.logits_zp) * ptq_qm.logits_scale
    assert float((fake.argmax(1) == real.argmax(1)).float().mean()) >= 0.95
    cos = torch.nn.functional.cosine_similarity(fake.flatten(), real.flatten(), dim=0)
    assert float(cos) > 0.99


def test_onnx_metadata_reproduces_the_input_quantization(clips):
    from kws.quant import input_spec_from_onnx, quantize_features

    feats, _ = clips
    qm, _ = ptq(make_model("tcn", 32, feats), feats)
    spec = input_spec_from_onnx(export_onnx(qm))
    assert torch.equal(quantize_features(feats[:20], **spec), quantize_input(qm, feats[:20]))
