"""Three small model families with a shared skeleton.

Every network is: standardize the features with one scalar mean and standard
deviation, reshape to an image, a stem convolution, ``depth`` blocks, global
average pooling, and a linear classifier. BatchNorm follows every convolution
and is folded into the convolution before quantization, so the inference graph
is convolutions, ReLUs, one pooling, and one matrix product.

Families (``width`` is the channel count C):

- ``dscnn``: the depthwise-separable CNN of the TinyML literature. Stem 10 x 4
  convolution with stride (2, 2) on the (time, mel) image, then ``depth``
  blocks of 3 x 3 depthwise plus 1 x 1 pointwise convolutions; the first block
  has stride (2, 2).
- ``cnn2d``: plain 3 x 3 convolutions. Stem stride (2, 2), first block stride
  (2, 2), remaining blocks stride 1.
- ``tcn``: 1-D temporal convolutions over time with mel bins as input
  channels, implemented as 2-D convolutions with (k, 1) kernels so export and
  counting share one code path. Stem kernel 3 with stride 2 in time, then
  ``depth`` dilated kernel-3 layers with dilations 1, 2, 4, 8, ... .

Feature geometry is (frames, bins) and the optional ``crop_frames`` keeps the
central window of that many frames for the shorter-input ablation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

NUM_CLASSES = 12


@dataclass(frozen=True)
class ModelConfig:
    family: str = "dscnn"
    width: int = 64
    depth: int = 4
    in_frames: int = 98
    in_bins: int = 40
    num_classes: int = NUM_CLASSES
    feature_mean: float = 0.0
    feature_std: float = 1.0
    crop_frames: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        return cls(**d)

    @property
    def frames(self) -> int:
        return self.crop_frames or self.in_frames


class ConvBNAct(nn.Sequential):
    """Convolution, BatchNorm, ReLU. ``groups`` makes it depthwise."""

    def __init__(self, cin, cout, kernel, stride=1, padding=0, dilation=1, groups=1):
        super().__init__(
            nn.Conv2d(
                cin,
                cout,
                kernel,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


def _dscnn_body(cfg: ModelConfig) -> nn.Sequential:
    c = cfg.width
    layers = [ConvBNAct(1, c, (10, 4), stride=(2, 2), padding=(4, 1))]
    for i in range(cfg.depth):
        stride = (2, 2) if i == 0 else (1, 1)
        layers.append(ConvBNAct(c, c, (3, 3), stride=stride, padding=(1, 1), groups=c))
        layers.append(ConvBNAct(c, c, (1, 1)))
    return nn.Sequential(*layers)


def _cnn2d_body(cfg: ModelConfig) -> nn.Sequential:
    c = cfg.width
    layers = [ConvBNAct(1, c, (3, 3), stride=(2, 2), padding=(1, 1))]
    for i in range(cfg.depth):
        stride = (2, 2) if i == 0 else (1, 1)
        layers.append(ConvBNAct(c, c, (3, 3), stride=stride, padding=(1, 1)))
    return nn.Sequential(*layers)


def _tcn_body(cfg: ModelConfig) -> nn.Sequential:
    c = cfg.width
    layers = [ConvBNAct(cfg.in_bins, c, (3, 1), stride=(2, 1), padding=(1, 0))]
    for i in range(cfg.depth):
        d = 2**i
        layers.append(ConvBNAct(c, c, (3, 1), padding=(d, 0), dilation=(d, 1)))
    return nn.Sequential(*layers)


BODIES = {"dscnn": _dscnn_body, "cnn2d": _cnn2d_body, "tcn": _tcn_body}
FAMILIES = tuple(BODIES)


class KWSNet(nn.Module):
    """Features (B, frames, bins) in, logits (B, classes) out."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.family not in BODIES:
            raise ValueError(f"unknown family {cfg.family!r}; choose from {FAMILIES}")
        self.cfg = cfg
        self.register_buffer("feature_mean", torch.tensor(float(cfg.feature_mean)))
        self.register_buffer("feature_inv_std", torch.tensor(1.0 / float(cfg.feature_std)))
        self.body = BODIES[cfg.family](cfg)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cfg.width, cfg.num_classes)

    def crop(self, x: Tensor) -> Tensor:
        """Keep the central ``crop_frames`` frames when the config asks for a shorter input."""
        if self.cfg.crop_frames is None or x.shape[1] == self.cfg.crop_frames:
            return x
        start = (x.shape[1] - self.cfg.crop_frames) // 2
        return x[:, start : start + self.cfg.crop_frames]

    def to_image(self, x: Tensor) -> Tensor:
        """(B, T, F) standardized features to the layout each family convolves over."""
        x = (x - self.feature_mean) * self.feature_inv_std
        if self.cfg.family == "tcn":
            return x.transpose(1, 2).unsqueeze(-1)  # (B, F, T, 1): bins are channels
        return x.unsqueeze(1)  # (B, 1, T, F)

    def forward(self, x: Tensor) -> Tensor:
        x = self.to_image(self.crop(x))
        x = self.body(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model(cfg: ModelConfig | dict) -> KWSNet:
    if isinstance(cfg, dict):
        cfg = ModelConfig.from_dict(cfg)
    return KWSNet(cfg)


@torch.no_grad()
def fold_batchnorm(model: KWSNet) -> KWSNet:
    """Return a copy with every BatchNorm folded into the preceding convolution.

    The folded convolution gets a bias; the BatchNorm becomes an identity. The
    arithmetic is exact in float64 and then cast back, so the folded network
    matches the original to float32 rounding.
    """
    import copy

    m = copy.deepcopy(model).eval()
    for block in m.body:
        if not isinstance(block, ConvBNAct):
            continue
        conv, bn = block[0], block[1]
        if not isinstance(bn, nn.BatchNorm2d):
            continue
        w = conv.weight.double()
        gamma = bn.weight.double()
        beta = bn.bias.double()
        mean = bn.running_mean.double()
        var = bn.running_var.double()
        scale = gamma / torch.sqrt(var + bn.eps)
        new_conv = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
        )
        new_conv.weight.copy_((w * scale.view(-1, 1, 1, 1)).float())
        bias = beta - mean * scale
        if conv.bias is not None:
            bias = bias + conv.bias.double() * scale
        new_conv.bias.copy_(bias.float())
        block[0] = new_conv
        block[1] = nn.Identity()
    return m
