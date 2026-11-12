# Deployment budget

The target is a Cortex-M4F-class microcontroller reading a MEMS microphone at
16 kHz. Three limits bound every model in this project. Two come directly from
the brief; the third is derived here from published measurements and is the
single constant `MAC_BUDGET` in `src/kws/budget.py` that every figure and
table uses.

| Resource | Budget | Origin |
| --- | --- | --- |
| Flash for int8 weights, biases, and per-channel scales | 64 kB (65,536 bytes) | Brief. |
| Peak activation RAM at int8 | 32 kB (32,768 bytes) | Brief. |
| Multiply-accumulates per inference | 2.0 million | Derived below. |

## Deriving the MAC budget

The CMSIS-NN paper (Lai, Suda, and Chandra, 2018, arXiv:1801.06601) measured
its int8 CIFAR-10 network on a NUCLEO-F746ZG board: "The runtime is measured on
a NUCLEO-F746ZG Mbed board with an Arm Cortex-M7 core running at 216 MHz", the
network's row in its Table 1 reads "24.7 M 99.1 ms" for operations and runtime,
and the text concludes "The compute throughput of the CPU is about 249 MOps per
second for running this network." That is 249e6 / 216e6 = 1.15 operations per
clock cycle.

The same literature counts a multiply-accumulate as two operations. Hello Edge
(Zhang et al., 2017, arXiv:1711.07128) states that its operation counts are
"the total number of multiplications and additions in the matrix-multiplication
operations in each layer", and its DS-CNN S row ("94.4% 38.6KB 5.4M") is
reproduced to within two percent by counting its layers at two operations per
multiply-accumulate. So 1.15 operations per cycle is 0.58 MACs per cycle.

A Cortex-M4F has the same SIMD multiply-accumulate instructions that CMSIS-NN
uses but a simpler, single-issue pipeline than the Cortex-M7, so 0.58 MACs per
cycle is an upper estimate for it. At the 168 MHz clock of the Cortex-M4F parts
commonly paired with a MEMS microphone, 0.58 MACs per cycle for 20 ms gives
0.58 x 168e6 x 0.020 = 1.9488 million MACs, which this project rounds up to a 2.0 million budget. The same
derivation at 100 MHz gives 1.16 million, so configurations near the line are
only marginal on a slower part; the report states this alongside the sweep.

The budget line is therefore an estimate from published kernel throughput, not
a measurement on a microcontroller. The project measures latency with ONNX
Runtime on a cluster CPU and on the laptop (Phase 4) and reports those numbers
as what they are: evidence that the graph executes correctly at int8, not a
microcontroller timing.

## Counting conventions

- MACs count convolution and linear layers only: output elements per clip
  times input channels per group times kernel taps, or inputs times outputs.
  Bias additions, ReLU, pooling, and feature standardization are not counted.
  The counter is `kws.budget.measure`; `tests/test_models.py` checks it by hand
  on a stem convolution (940,800 MACs), a depthwise layer (54,000), and a
  pointwise layer (144,000).
- Flash before export: one byte per folded weight plus twelve bytes per output
  channel (int32 bias, int32 requantization multiplier, int32 shift). After
  export, the bytes of the int8 initializers and their scales and zero points
  in the ONNX graph.
- RAM: the largest sum of live activation tensors at one byte per element,
  with the input features counted as live until the first layer consumes
  them. For these sequential networks the live set at a layer is its input
  and its output.

## Reference point

Hello Edge's DS-CNN S used a 49-frame by 10-coefficient MFCC input (40 ms
window, 20 ms stride). This project's brief fixes a 98-frame by 40-bin log-mel
input (30 ms window, 10 ms hop), which has eight times as many input elements,
so the same architecture costs several times more here. The Phase 2 baseline
keeps the published architecture (64 channels, four depthwise-separable blocks)
as the reference and the Phase 3 sweep covers the widths that meet the budget
on this input.
