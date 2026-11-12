# edge-kws

Noise-robust keyword spotting that fits a microcontroller.

## The problem

A battery-powered device listens through a single MEMS microphone at 16 kHz and
has to notice ten spoken commands (yes, no, up, down, left, right, on, off, stop,
go) while rejecting everything else as either other speech ("unknown") or no
speech at all ("silence"). This is the twelve-class protocol of the Google
Speech Commands v2 dataset. The processor is a Cortex-M4F-class core, which sets
three hard limits: int8 weights must occupy less than 64 kB of flash, the
largest set of simultaneously live activations must fit in 32 kB of RAM, and
the multiply-accumulate count per inference must be low enough for a decision
in under about 20 ms, so the device can re-evaluate every 100 ms and still
sleep most of the time.

The repository answers four engineering questions in order.

1. Which small architecture family (depthwise-separable 2-D convolution, plain
   2-D convolution, or dilated 1-D temporal convolution) gives the best accuracy
   per parameter and per multiply-accumulate, measured over three widths and
   five seeds each.
2. What int8 quantization costs, comparing post-training static quantization
   with quantization-aware fine-tuning, again over five seeds.
3. How accuracy falls as additive background noise rises, evaluated at clean,
   20, 10, 5, and 0 dB signal-to-noise ratio using background recordings that
   the training set never saw.
4. Which design choices matter, established by changing one factor at a time
   from the best configuration and reporting paired per-seed differences with
   bootstrap confidence intervals.

Training runs on a SLURM cluster; quantization, latency measurement, the live
microphone demo, and the report are produced on a laptop.

## Layout

| Path | Contents |
| --- | --- |
| `src/kws/` | The Python package: features, data, models, training, quantization, budget accounting, statistics. |
| `scripts/` | Command-line entry points, cluster sync, figure generation, the microphone demo. |
| `slurm/` | Batch scripts for the baseline, the sweep, quantization, robustness, and ablation jobs. |
| `tests/` | Unit tests that run on a 2,000-clip local subset of the data. |
| `results/` | Machine-readable outputs: one JSON record per run, aggregated CSV tables, manifests, schemas. |
| `figures/` | Figures generated from `results/` by scripts in `scripts/`. |
| `report/` | The written report. Every number in it cites the file in `results/` it came from. |
| `docs/` | Working documents, including the delegation protocol for subagents. |
| `NOTES.md` | Running log of the current phase, decisions, and open problems. |

## Conventions

Every number, log, figure, and screenshot in this repository is real output of
code in this repository. Every configuration is trained with at least five
seeds, tables report minimum, median, and maximum, and figures show every seed.
Synthetic or augmented inputs are labeled as such wherever they appear.

## Reproduction

The local environment is a plain virtual environment pinned in
`pyproject.toml`:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/ruff check src scripts tests
```

Cluster steps are driven from the laptop through `scripts/sync.sh` (copies the
repository to the cluster) and `scripts/remote.sh <command>` (runs a command in
the remote project directory). Both assume an SSH alias `klone` that the user
has already authenticated.
