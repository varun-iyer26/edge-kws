"""Model skeleton checks and a by-hand verification of the MAC counter."""

import pytest
import torch

from kws.budget import conv_macs, measure
from kws.models import FAMILIES, ConvBNAct, ModelConfig, build_model, fold_batchnorm


@pytest.mark.parametrize("family", FAMILIES)
def test_forward_shape_and_budget_fields(family):
    cfg = ModelConfig(family=family, width=16, depth=3)
    model = build_model(cfg)
    x = torch.randn(2, 98, 40)
    y = model(x)
    assert y.shape == (2, 12)
    b = measure(model, x[:1])
    d = b.to_dict()
    assert d["macs"] > 0 and d["weights_folded"] > 0 and d["peak_activation_bytes_est"] > 0
    assert d["params_trainable"] == sum(p.numel() for p in model.parameters())


def test_crop_frames_keeps_the_center():
    cfg = ModelConfig(family="dscnn", width=8, depth=2, crop_frames=48)
    model = build_model(cfg)
    x = torch.arange(98.0).view(1, 98, 1).expand(1, 98, 40).clone()
    cropped = model.crop(x)
    assert cropped.shape == (1, 48, 40)
    assert cropped[0, 0, 0].item() == 25.0 and cropped[0, -1, 0].item() == 72.0
    assert model(x).shape == (1, 12)


def test_mac_counter_matches_hand_calculation_for_one_convolution():
    # Stem of the dscnn family: 1 -> 24 channels, 10 x 4 kernel, stride (2, 2), pad (4, 1)
    # on a 98 x 40 input. Output is 49 x 20. Each output element needs 1 * 10 * 4 = 40 MACs.
    conv = torch.nn.Conv2d(1, 24, (10, 4), stride=(2, 2), padding=(4, 1), bias=False)
    out = conv(torch.zeros(1, 1, 98, 40))
    assert out.shape == (1, 24, 49, 20)
    by_hand = 24 * 49 * 20 * 40
    assert conv_macs(conv, out) == by_hand == 940_800

    # Depthwise 3 x 3 on 24 channels at 25 x 10: 9 taps per output element.
    dw = torch.nn.Conv2d(24, 24, 3, padding=1, groups=24, bias=False)
    out = dw(torch.zeros(1, 24, 25, 10))
    assert conv_macs(dw, out) == 24 * 25 * 10 * 9 == 54_000

    # Pointwise 24 -> 24 at 25 x 10: 24 taps per output element.
    pw = torch.nn.Conv2d(24, 24, 1, bias=False)
    out = pw(torch.zeros(1, 24, 25, 10))
    assert conv_macs(pw, out) == 24 * 25 * 10 * 24 == 144_000


def test_whole_network_macs_equal_sum_of_hand_counted_layers():
    cfg = ModelConfig(family="dscnn", width=24, depth=4)
    model = build_model(cfg)
    b = measure(model, torch.zeros(1, 98, 40))
    stem = 24 * 49 * 20 * 40
    block = 24 * 25 * 10 * 9 + 24 * 25 * 10 * 24
    fc = 24 * 12
    assert b.macs == stem + 4 * block + fc == 940_800 + 4 * 198_000 + 288


def test_fold_batchnorm_preserves_outputs():
    torch.manual_seed(0)
    cfg = ModelConfig(family="cnn2d", width=12, depth=2)
    model = build_model(cfg)
    # Give BatchNorm non-trivial statistics by running a few training batches.
    model.train()
    for _ in range(3):
        model(torch.randn(8, 98, 40))
    model.eval()
    folded = fold_batchnorm(model)
    x = torch.randn(4, 98, 40)
    with torch.no_grad():
        a, b = model(x), folded(x)
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()
    for block in folded.body:
        if isinstance(block, ConvBNAct):
            assert isinstance(block[1], torch.nn.Identity)
            assert block[0].bias is not None
