"""Int8 quantization, quantization-aware fine-tuning, ONNX export, and deployment accounting.

Scheme (what an int8 microcontroller runtime executes):

- BatchNorm is folded into each convolution first (:func:`kws.models.fold_batchnorm`).
- Weights: per-output-channel symmetric int8, zero point 0, scale ``max|w| / 127``.
- Activations: per-tensor affine int8; scale and zero point come from the
  minimum and maximum seen on the calibration set, widened to include 0.
- Bias: int32 at scale ``x_scale * w_scale[c]``.
- Every convolution in these networks is followed by ReLU. A post-ReLU range
  starts at 0, so its zero point is -128 and int8 saturation is the ReLU.
- Global average pool: int32 sum, then requantization (the ``com.microsoft``
  ``QLinearGlobalAveragePool`` operator in the ONNX graph).
- Classifier: a 1 x 1 ``QLinearConv`` over the pooled ``(C, 1, 1)`` tensor, so
  its weights are per-channel like every other layer; logits are dequantized
  at the graph output.
- Requantization: ``y = clamp(round_half_even(float32(acc) * float32(x_s * w_s
  / y_s)) + y_zp, -128, 127)``, which is onnxruntime's arithmetic. The PyTorch
  integer path in this module reproduces it: accumulation is exact (float64 on
  integer values) and only the final multiply is float32.

The int8 graph input is the standardized feature image, already quantized and
laid out for the family. A device front end emits it directly: the scalar
standardization folds into the input scale and zero point.
:func:`quantize_input` performs that step identically for both paths.

Flash is the byte count of every ONNX initializer: int8 weights, int32 biases,
float32 scales, and int8 zero points. Peak activation RAM comes from a
liveness pass over the exported graph: a tensor is live from the node that
produces it to the last node that reads it, and the peak is the largest sum of
live tensor bytes at any node. The pass assumes no buffer sharing and no
kernel scratch memory (for example im2col buffers), which a runtime may add.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kws.models import ConvBNAct, KWSNet, fold_batchnorm

QMIN, QMAX = -128, 127
ONNX_IR_VERSION = 9  # onnxruntime 1.31 accepts IR versions up to 13
ONNX_OPSET = 13


# ------------------------------------------------------------------ qparams
def affine_qparams(lo: float, hi: float) -> tuple[float, int]:
    """Per-tensor affine int8 scale and zero point for the range [lo, hi], widened to include 0."""
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    scale = (hi - lo) / (QMAX - QMIN)
    if scale <= 0.0:
        scale = 1e-8
    zp = int(round(QMIN - lo / scale))
    return float(np.float32(scale)), int(min(QMAX, max(QMIN, zp)))


def quantize_weight(w: Tensor) -> tuple[Tensor, Tensor]:
    """Per-output-channel symmetric int8: returns (int8 weight, float32 scale per channel)."""
    w = w.detach().double()
    amax = w.reshape(w.shape[0], -1).abs().amax(dim=1).clamp_min(1e-12)
    scale = (amax / 127.0).float()
    q = torch.round(w / scale.double().view(-1, *([1] * (w.dim() - 1)))).clamp(-127, 127)
    return q.to(torch.int8), scale


def _requant_multiplier(x_scale: float, w_scale: Tensor, y_scale: float) -> Tensor:
    """float32 ``x_scale * w_scale / y_scale`` in onnxruntime's operation order."""
    xs = np.float32(x_scale)
    ws = w_scale.detach().cpu().numpy().astype(np.float32)
    ys = np.float32(y_scale)
    return torch.from_numpy(((xs * ws) / ys).astype(np.float32))


# ------------------------------------------------------------- int8 model
@dataclass
class QConv:
    weight: Tensor  # int8 (Cout, Cin / groups, kh, kw)
    w_scale: Tensor  # float32 (Cout,)
    bias: Tensor  # int32 (Cout,)
    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]
    groups: int
    x_scale: float
    x_zp: int
    y_scale: float
    y_zp: int


@dataclass
class QModel:
    family: str
    crop_frames: int | None
    feature_mean: float
    feature_inv_std: float
    in_scale: float
    in_zp: int
    convs: list[QConv]
    pool_scale: float
    pool_zp: int
    fc: QConv
    num_classes: int
    meta: dict = field(default_factory=dict)

    @property
    def logits_scale(self) -> float:
        return self.fc.y_scale

    @property
    def logits_zp(self) -> int:
        return self.fc.y_zp


def _image(model: KWSNet, feats: Tensor) -> Tensor:
    return model.to_image(model.crop(feats))


@torch.no_grad()
def float_taps(model: KWSNet, feats: Tensor) -> list[Tensor]:
    """Every tensor the int8 path quantizes: input image, each block output, pool, logits."""
    taps = []
    x = _image(model, feats)
    taps.append(x)
    for block in model.body:
        x = block(x)
        taps.append(x)
    x = model.pool(x).flatten(1)
    taps.append(x)
    taps.append(model.fc(x))
    return taps


@torch.no_grad()
def calibrate_ranges(
    model: KWSNet, batches: Iterable[Tensor], device: str | torch.device = "cpu"
) -> list[tuple[float, float]]:
    """Min and max of every quantized tensor over the calibration batches (BN-folded model)."""
    model = model.to(device).eval()
    ranges: list[list[float]] | None = None
    for feats in batches:
        taps = float_taps(model, feats.to(device).float())
        if ranges is None:
            ranges = [[math.inf, -math.inf] for _ in taps]
        for r, t in zip(ranges, taps, strict=True):
            r[0] = min(r[0], float(t.min()))
            r[1] = max(r[1], float(t.max()))
    if ranges is None:
        raise ValueError("no calibration batches")
    return [(lo, hi) for lo, hi in ranges]


def _qconv(conv: nn.Conv2d | nn.Linear, x_q: tuple[float, int], y_q: tuple[float, int]) -> QConv:
    w = conv.weight.detach()
    if isinstance(conv, nn.Linear):
        w = w.view(w.shape[0], w.shape[1], 1, 1)
        stride, padding, dilation, groups = (1, 1), (0, 0), (1, 1), 1
    else:
        stride, padding, dilation, groups = conv.stride, conv.padding, conv.dilation, conv.groups
    wq, ws = quantize_weight(w)
    b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(w.shape[0]).double()
    bq = torch.round(b / (x_q[0] * ws.double())).clamp(-(2**31), 2**31 - 1).to(torch.int32)
    return QConv(
        wq, ws, bq, tuple(stride), tuple(padding), tuple(dilation), int(groups),
        x_q[0], x_q[1], y_q[0], y_q[1],
    )


def build_qmodel(folded: KWSNet, ranges: list[tuple[float, float]]) -> QModel:
    """Int8 model from a BN-folded float model and the ranges of its quantized tensors."""
    qp = [affine_qparams(lo, hi) for lo, hi in ranges]
    blocks = [b for b in folded.body if isinstance(b, ConvBNAct)]
    if len(qp) != len(blocks) + 3:
        raise ValueError(f"{len(qp)} ranges for {len(blocks)} blocks; expected blocks + 3")
    convs = [_qconv(b[0], qp[i], qp[i + 1]) for i, b in enumerate(blocks)]
    pool_q = qp[len(blocks) + 1]
    fc = _qconv(folded.fc, pool_q, qp[len(blocks) + 2])
    cfg = folded.cfg
    tcn = cfg.family == "tcn"
    input_shape = (1, cfg.in_bins, cfg.frames, 1) if tcn else (1, 1, cfg.frames, cfg.in_bins)
    return QModel(
        family=folded.cfg.family,
        crop_frames=folded.cfg.crop_frames,
        feature_mean=float(folded.feature_mean),
        feature_inv_std=float(folded.feature_inv_std),
        in_scale=qp[0][0],
        in_zp=qp[0][1],
        convs=convs,
        pool_scale=pool_q[0],
        pool_zp=pool_q[1],
        fc=fc,
        num_classes=folded.cfg.num_classes,
        meta={"ranges": [list(r) for r in ranges], "input_shape": list(input_shape)},
    )


def post_training_quantize(
    model: KWSNet, calib_batches: Iterable[Tensor], device: str | torch.device = "cpu"
) -> tuple[QModel, KWSNet]:
    """Static PTQ: fold BatchNorm, calibrate activation ranges, quantize. Returns (int8, folded)."""
    folded = fold_batchnorm(model.cpu()).eval()
    ranges = calibrate_ranges(folded, calib_batches, device)
    return build_qmodel(folded.cpu(), ranges), folded.cpu()


@torch.no_grad()
def quantize_features(
    feats: Tensor, family: str, crop_frames: int | None, feature_mean: float,
    feature_inv_std: float, in_scale: float, in_zp: int,
) -> Tensor:
    """(B, T, F) float features to the int8 graph input: crop, standardize, lay out, quantize."""
    x = feats.float()
    if crop_frames is not None and x.shape[1] != crop_frames:
        start = (x.shape[1] - crop_frames) // 2
        x = x[:, start : start + crop_frames]
    x = (x - np.float32(feature_mean)) * np.float32(feature_inv_std)
    x = x.transpose(1, 2).unsqueeze(-1) if family == "tcn" else x.unsqueeze(1)
    q = torch.round(x / np.float32(in_scale)) + in_zp
    return q.clamp(QMIN, QMAX).to(torch.int8)


def quantize_input(qm: QModel, feats: Tensor) -> Tensor:
    """The int8 graph input for ``qm``; shared by the PyTorch and ONNX paths."""
    return quantize_features(feats, qm.family, qm.crop_frames, qm.feature_mean,
                             qm.feature_inv_std, qm.in_scale, qm.in_zp)


def input_spec_from_onnx(model) -> dict:
    """The arguments of :func:`quantize_features` stored in an exported graph's metadata."""
    props = {p.key: p.value for p in model.metadata_props}
    crop = props["crop_frames"]
    return {
        "family": props["family"],
        "crop_frames": None if crop == "None" else int(crop),
        "feature_mean": float(props["feature_mean"]),
        "feature_inv_std": float(props["feature_inv_std"]),
        "in_scale": float(props["input_scale"]),
        "in_zp": int(props["input_zero_point"]),
    }


def qconv_forward(c: QConv, xq: Tensor) -> Tensor:
    x = xq.double() - c.x_zp
    acc = F.conv2d(x, c.weight.double(), None, c.stride, c.padding, c.dilation, c.groups)
    acc = acc + c.bias.double().view(1, -1, 1, 1)
    m = _requant_multiplier(c.x_scale, c.w_scale, c.y_scale).view(1, -1, 1, 1)
    y = torch.round(acc.float() * m) + c.y_zp
    return y.clamp(QMIN, QMAX).to(torch.int8)


def qpool_forward(xq: Tensor, x_scale: float, x_zp: int, y_scale: float, y_zp: int) -> Tensor:
    n = xq.shape[2] * xq.shape[3]
    acc = xq.to(torch.int64).sum(dim=(2, 3), keepdim=True) - x_zp * n
    m = np.float32(x_scale) / (np.float32(y_scale) * np.float32(n))
    y = torch.round(acc.float() * float(m)) + y_zp
    return y.clamp(QMIN, QMAX).to(torch.int8)


@torch.no_grad()
def int8_forward(qm: QModel, xq: Tensor) -> Tensor:
    """Integer inference from the int8 input image; returns int8 logits (B, classes)."""
    x = xq
    for c in qm.convs:
        x = qconv_forward(c, x)
    last = qm.convs[-1]
    x = qpool_forward(x, last.y_scale, last.y_zp, qm.pool_scale, qm.pool_zp)
    return qconv_forward(qm.fc, x).flatten(1)


def dequantize_logits(qm: QModel, logits_q: Tensor) -> Tensor:
    return (logits_q.float() - qm.logits_zp) * np.float32(qm.logits_scale)


def int8_predict(qm: QModel, feats: Tensor) -> Tensor:
    return dequantize_logits(qm, int8_forward(qm, quantize_input(qm, feats)))


def save_qmodel(qm: QModel, path: str | Path) -> None:
    torch.save(qm, path)


def load_qmodel(path: str | Path) -> QModel:
    return torch.load(path, weights_only=False)


# --------------------------------------------------------------------- QAT
class FakeQuantNet(nn.Module):
    """BN-folded float network with fake quantization at every point the int8 path quantizes.

    Weights are fake-quantized per channel (symmetric) on every forward;
    activations per tensor (affine) with ranges tracked by an exponential
    moving average during training and frozen in eval mode. The fake-quant
    operators pass gradients straight through inside the representable range
    and block them outside it (the clipped straight-through estimator).
    """

    def __init__(self, folded: KWSNet, ranges: list[tuple[float, float]], momentum: float = 0.01):
        super().__init__()
        self.net = copy.deepcopy(folded)
        self.momentum = momentum
        self.register_buffer("ranges", torch.tensor(ranges, dtype=torch.float64))

    def _fq_act(self, x: Tensor, k: int) -> Tensor:
        if self.training:
            lo, hi = float(x.detach().min()), float(x.detach().max())
            m = self.momentum
            self.ranges[k, 0] = (1 - m) * self.ranges[k, 0] + m * lo
            self.ranges[k, 1] = (1 - m) * self.ranges[k, 1] + m * hi
        scale, zp = affine_qparams(float(self.ranges[k, 0]), float(self.ranges[k, 1]))
        return torch.fake_quantize_per_tensor_affine(x, scale, zp, QMIN, QMAX)

    @staticmethod
    def _fq_weight(w: Tensor) -> Tensor:
        flat = w.detach().reshape(w.shape[0], -1)
        scale = (flat.abs().amax(dim=1).clamp_min(1e-12) / 127.0).float()
        zp = torch.zeros(w.shape[0], dtype=torch.int32, device=w.device)
        return torch.fake_quantize_per_channel_affine(w, scale, zp, 0, -127, 127)

    def forward(self, feats: Tensor) -> Tensor:
        net = self.net
        x = self._fq_act(_image(net, feats), 0)
        k = 1
        for block in net.body:
            conv = block[0]
            w = self._fq_weight(conv.weight)
            x = F.conv2d(x, w, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)
            x = self._fq_act(F.relu(x), k)
            k += 1
        x = self._fq_act(net.pool(x).flatten(1), k)
        x = F.linear(x, self._fq_weight(net.fc.weight), net.fc.bias)
        return self._fq_act(x, k + 1)

    def to_qmodel(self) -> QModel:
        return build_qmodel(self.net.cpu().eval(), [tuple(r) for r in self.ranges.tolist()])


def qat_finetune(
    folded: KWSNet,
    ranges: list[tuple[float, float]],
    train_batches: Callable[[int], Iterable[tuple[Tensor, Tensor]]],
    epochs: int,
    lr: float = 1e-4,
    label_smoothing: float = 0.1,
    grad_clip: float = 5.0,
    device: str | torch.device = "cpu",
    steps_per_epoch: int | None = None,
) -> tuple[QModel, list[dict]]:
    """Fine-tune with fake quantization; ``train_batches(epoch)`` yields (features, labels).

    AdamW without weight decay at a cosine-decayed ``lr``. Returns the int8
    model built from the fine-tuned weights and the QAT ranges, and a per-epoch log.
    """
    fq = FakeQuantNet(folded, ranges).to(device)
    opt = torch.optim.AdamW(fq.net.parameters(), lr=lr, weight_decay=0.0)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    total = None if steps_per_epoch is None else steps_per_epoch * epochs
    step, log = 0, []
    for epoch in range(epochs):
        fq.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for feats, y in train_batches(epoch):
            feats, y = feats.to(device).float(), y.to(device)
            if total:
                for g in opt.param_groups:
                    g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            logits = fq(feats)
            loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(fq.net.parameters(), grad_clip)
            opt.step()
            step += 1
            loss_sum += float(loss.detach()) * y.shape[0]
            correct += int((logits.argmax(1) == y).sum())
            seen += y.shape[0]
        log.append({"epoch": epoch + 1, "train_loss": loss_sum / seen, "train_acc": correct / seen})
    fq.eval()
    return fq.cpu().to_qmodel(), log


# -------------------------------------------------------------------- ONNX
def export_onnx(qm: QModel, path: str | Path | None = None):
    """Write the int8 graph (QLinearConv, QLinearGlobalAveragePool, DequantizeLinear).

    Activation scale and zero point initializers are shared by the producer and
    consumer of each tensor, so each is stored once. Every intermediate tensor
    carries its shape in ``value_info`` with a symbolic batch dimension ``N``.
    Returns the ``onnx.ModelProto``.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    inits, nodes, value_info = [], [], []

    def add(name: str, arr: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(arr, name))
        return name

    def act_qparams(prefix: str, scale: float, zp: int) -> tuple[str, str]:
        return (
            add(f"{prefix}_scale", np.array(scale, dtype=np.float32)),
            add(f"{prefix}_zp", np.array(zp, dtype=np.int8)),
        )

    shapes = _int8_shapes(qm)
    in_shape = shapes["x_q"]
    graph_in = helper.make_tensor_value_info("x_q", TensorProto.INT8, ["N", *in_shape[1:]])
    cur, cur_q = "x_q", act_qparams("x_q", qm.in_scale, qm.in_zp)
    for i, c in enumerate(qm.convs):
        out = f"a{i}"
        out_q = act_qparams(out, c.y_scale, c.y_zp)
        w = add(f"conv{i}_w", c.weight.numpy())
        ws = add(f"conv{i}_w_scale", c.w_scale.numpy().astype(np.float32))
        wz = add(f"conv{i}_w_zp", np.zeros(c.weight.shape[0], dtype=np.int8))
        b = add(f"conv{i}_b", c.bias.numpy().astype(np.int32))
        nodes.append(
            helper.make_node(
                "QLinearConv",
                [cur, *cur_q, w, ws, wz, *out_q, b],
                [out],
                name=f"conv{i}",
                kernel_shape=list(c.weight.shape[2:]),
                strides=list(c.stride),
                pads=[c.padding[0], c.padding[1], c.padding[0], c.padding[1]],
                dilations=list(c.dilation),
                group=c.groups,
            )
        )
        value_info.append(
            helper.make_tensor_value_info(out, TensorProto.INT8, ["N", *shapes[out][1:]])
        )
        cur, cur_q = out, out_q
    pool_q = act_qparams("pool", qm.pool_scale, qm.pool_zp)
    nodes.append(
        helper.make_node(
            "QLinearGlobalAveragePool",
            [cur, *cur_q, *pool_q],
            ["pool"],
            name="pool",
            domain="com.microsoft",
            channels_last=0,
        )
    )
    value_info.append(
        helper.make_tensor_value_info("pool", TensorProto.INT8, ["N", *shapes["pool"][1:]])
    )
    c = qm.fc
    logit_q = act_qparams("logits_q", c.y_scale, c.y_zp)
    nodes.append(
        helper.make_node(
            "QLinearConv",
            [
                "pool", *pool_q,
                add("fc_w", c.weight.numpy()),
                add("fc_w_scale", c.w_scale.numpy().astype(np.float32)),
                add("fc_w_zp", np.zeros(c.weight.shape[0], dtype=np.int8)),
                *logit_q,
                add("fc_b", c.bias.numpy().astype(np.int32)),
            ],
            ["fc4d"],
            name="fc",
            kernel_shape=[1, 1],
        )
    )
    value_info.append(
        helper.make_tensor_value_info("fc4d", TensorProto.INT8, ["N", qm.num_classes, 1, 1])
    )
    nodes.append(helper.make_node("Flatten", ["fc4d"], ["logits_q"], name="flatten", axis=1))
    value_info.append(
        helper.make_tensor_value_info("logits_q", TensorProto.INT8, ["N", qm.num_classes])
    )
    nodes.append(
        helper.make_node("DequantizeLinear", ["logits_q", *logit_q], ["logits"], name="dequant")
    )
    graph_out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", qm.num_classes])
    graph = helper.make_graph(
        nodes, "kws_int8", [graph_in], [graph_out], inits, value_info=value_info
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", ONNX_OPSET),
            helper.make_opsetid("com.microsoft", 1),
        ],
        ir_version=ONNX_IR_VERSION,
        producer_name="edge-kws",
    )
    meta = {
        "family": qm.family,
        "input_scale": repr(qm.in_scale),
        "input_zero_point": str(qm.in_zp),
        "feature_mean": repr(qm.feature_mean),
        "feature_inv_std": repr(qm.feature_inv_std),
        "crop_frames": str(qm.crop_frames),
    }
    onnx.helper.set_model_props(model, meta)
    if path is not None:
        onnx.save(model, str(path))
    return model


@torch.no_grad()
def _int8_shapes(qm: QModel) -> dict[str, tuple[int, ...]]:
    """Shape of every graph tensor for batch 1, from the PyTorch integer path."""
    x = torch.zeros(tuple(qm.meta["input_shape"]), dtype=torch.int8)
    out = {"x_q": tuple(x.shape)}
    for i, c in enumerate(qm.convs):
        x = qconv_forward(c, x)
        out[f"a{i}"] = tuple(x.shape)
    last = qm.convs[-1]
    x = qpool_forward(x, last.y_scale, last.y_zp, qm.pool_scale, qm.pool_zp)
    out["pool"] = tuple(x.shape)
    return out


def onnx_session(model_or_path):
    """onnxruntime CPU session with graph optimizations off, so the graph runs as exported."""
    import onnxruntime as ort

    if isinstance(model_or_path, str | Path):
        data = str(model_or_path)
    else:
        data = model_or_path.SerializeToString()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])


def onnx_run(session, xq: Tensor) -> dict[str, np.ndarray]:
    """Run the graph on an int8 input image; returns every graph output by name."""
    names = [o.name for o in session.get_outputs()]
    return dict(zip(names, session.run(None, {"x_q": xq.numpy()}), strict=True))


def with_int8_logits_output(model):
    """Copy of the graph that also outputs ``logits_q`` so the int8 values can be compared."""
    from onnx import TensorProto, helper

    m = copy.deepcopy(model)
    m.graph.output.append(helper.make_tensor_value_info("logits_q", TensorProto.INT8, None))
    for vi in m.graph.value_info:
        if vi.name == "logits_q":
            m.graph.output[-1].CopyFrom(vi)
    return m


# --------------------------------------------------------------- accounting
_ONNX_ITEMSIZE = {1: 4, 2: 1, 3: 1, 5: 2, 6: 4, 7: 8, 10: 2, 11: 8, 16: 2}  # by TensorProto type


def flash_bytes(model) -> dict:
    """Flash as the bytes of every initializer, split into weights, biases, scales, zero points."""
    from onnx import numpy_helper

    parts = {"weights_int8": 0, "bias_int32": 0, "scales_float32": 0, "zero_points_int8": 0}
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        n = int(arr.nbytes)
        if init.name.endswith("_zp"):
            parts["zero_points_int8"] += n
        elif init.name.endswith("_scale"):
            parts["scales_float32"] += n
        elif init.name.endswith("_b"):
            parts["bias_int32"] += n
        elif init.name.endswith("_w"):
            parts["weights_int8"] += n
        else:
            raise ValueError(f"unclassified initializer {init.name}")
    parts["total"] = sum(parts.values())
    return parts


def _tensor_bytes(vi, batch: int) -> int:
    t = vi.type.tensor_type
    n = 1
    for d in t.shape.dim:
        n *= d.dim_value if d.HasField("dim_value") else batch
    return n * _ONNX_ITEMSIZE[t.elem_type]


def peak_activation_bytes(model, batch: int = 1) -> dict:
    """Liveness pass: the largest sum of simultaneously live activation bytes at any node.

    A graph input is live from the start; a node output from its node; each
    tensor stays live through its last consumer (graph outputs to the end).
    While a node runs, its inputs and outputs are both live.
    """
    g = model.graph
    init = {i.name for i in g.initializer}
    infos = {vi.name: vi for vi in [*g.input, *g.output, *g.value_info]}
    birth: dict[str, int] = {vi.name: -1 for vi in g.input if vi.name not in init}
    last: dict[str, int] = {}
    for i, node in enumerate(g.node):
        for t in node.input:
            if t and t not in init:
                last[t] = i
        for t in node.output:
            birth[t] = i
    for vi in g.output:
        last[vi.name] = len(g.node)
    missing = [t for t in birth if t not in infos]
    if missing:
        raise ValueError(f"no shape for tensors {missing}")
    size = {t: _tensor_bytes(infos[t], batch) for t in birth}
    per_node = []
    for i, node in enumerate(g.node):
        live = [t for t in birth if birth[t] <= i <= last.get(t, birth[t])]
        per_node.append({"node": node.name, "op": node.op_type, "live": live,
                         "bytes": sum(size[t] for t in live)})
    peak = max(per_node, key=lambda r: r["bytes"])
    return {"peak_bytes": peak["bytes"], "peak_node": peak["node"], "peak_live": peak["live"],
            "per_node": [{k: r[k] for k in ("node", "op", "bytes")} for r in per_node],
            "tensor_bytes": size}
