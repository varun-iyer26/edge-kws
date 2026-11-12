"""Resource accounting: multiply-accumulates, parameters, flash, and peak activation memory.

MACs are counted by forward hooks on every convolution and linear layer:
for a convolution, output elements per clip times (input channels / groups)
times kernel taps; for a linear layer, inputs times outputs. Additions for
bias and the ReLUs, pooling, and the feature standardization are not counted,
which is the convention of the TinyML keyword-spotting literature when "MACs"
is used (that literature's "ops" is twice this number).

Flash is estimated for an int8 deployment: one byte per folded weight, plus
twelve bytes per output channel for the int32 bias, the int32 requantization
multiplier, and the int32 shift that fixed-point runtimes store per channel.
The ONNX-level accounting in :mod:`kws.quant` replaces this estimate for the
exported models.

Peak activation memory is the largest sum of simultaneously live activation
tensors at int8 (one byte per element). For these sequential networks the live
set at any layer is its input and its output, so the peak is the maximum over
layers of input plus output elements. The ONNX liveness pass in
:mod:`kws.quant` confirms this on the exported graph.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

PER_CHANNEL_OVERHEAD_BYTES = 12  # int32 bias + int32 multiplier + int32 shift

# Deployment budget. Flash and RAM are from the brief. The MAC budget is derived
# in docs/BUDGET.md from published Cortex-M int8 kernel throughput and recorded
# here as the single constant every figure and table uses.
FLASH_BUDGET_BYTES = 64 * 1024
RAM_BUDGET_BYTES = 32 * 1024
MAC_BUDGET = 2_000_000


@dataclass
class LayerCost:
    name: str
    kind: str
    macs: int
    weights: int
    out_channels: int
    in_elements: int
    out_elements: int


@dataclass
class Budget:
    macs: int
    params_trainable: int
    weights_folded: int
    flash_bytes_est: int
    peak_activation_bytes_est: int
    layers: list[LayerCost]

    def to_dict(self) -> dict:
        return {
            "macs": self.macs,
            "params_trainable": self.params_trainable,
            "weights_folded": self.weights_folded,
            "flash_bytes_est": self.flash_bytes_est,
            "peak_activation_bytes_est": self.peak_activation_bytes_est,
            "under_mac_budget": self.macs <= MAC_BUDGET,
            "under_flash_budget": self.flash_bytes_est <= FLASH_BUDGET_BYTES,
            "under_ram_budget": self.peak_activation_bytes_est <= RAM_BUDGET_BYTES,
            "layers": [vars(layer) for layer in self.layers],
        }


def conv_macs(module: nn.Conv2d, output: torch.Tensor) -> int:
    """MACs for one clip: output elements times taps per output element."""
    taps = module.in_channels // module.groups
    for k in module.kernel_size:
        taps *= k
    out_per_clip = output.numel() // output.shape[0]
    return int(out_per_clip * taps)


def conv_folded_weights(module: nn.Conv2d) -> int:
    return int(module.weight.numel())


@torch.no_grad()
def measure(model: nn.Module, example: torch.Tensor) -> Budget:
    """Run one forward pass with hooks and return every cost the sweep records."""
    layers: list[LayerCost] = []
    handles = []

    def hook(name: str):
        def fn(module, inputs, output):
            x = inputs[0]
            if isinstance(module, nn.Conv2d):
                macs = conv_macs(module, output)
                weights = conv_folded_weights(module)
                kind = "depthwise" if module.groups == module.in_channels > 1 else "conv"
                cout = module.out_channels
            elif isinstance(module, nn.Linear):
                macs = int(module.in_features * module.out_features)
                weights = int(module.weight.numel())
                kind = "linear"
                cout = module.out_features
            else:
                return
            layers.append(
                LayerCost(
                    name=name,
                    kind=kind,
                    macs=macs,
                    weights=weights,
                    out_channels=cout,
                    in_elements=int(x.numel() // x.shape[0]),
                    out_elements=int(output.numel() // output.shape[0]),
                )
            )

        return fn

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d | nn.Linear):
            handles.append(module.register_forward_hook(hook(name)))
    was_training = model.training
    model.eval()
    model(example)
    model.train(was_training)
    for h in handles:
        h.remove()

    macs = sum(layer.macs for layer in layers)
    weights = sum(layer.weights for layer in layers)
    channels = sum(layer.out_channels for layer in layers)
    flash = weights + channels * PER_CHANNEL_OVERHEAD_BYTES
    peak = max(layer.in_elements + layer.out_elements for layer in layers)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return Budget(macs, params, weights, flash, peak, layers)
