# edge-kws

Keyword spotting at a microcontroller budget under held-out noise.

The written report is [report/README.md](report/README.md); its audit is
[report/AUDIT.md](report/AUDIT.md). Every number in the report cites the file in
`results/` it came from.

## The problem

A device listens through one microphone at 16 kHz and has to recognize ten
spoken commands (yes, no, up, down, left, right, on, off, stop, go) while
rejecting other speech ("unknown") and the absence of speech ("silence"): the
twelve-class protocol of the Speech Commands v0.02 dataset. The target is a
Cortex-M4F-class core, which this project sets as at most 64 kB of int8 flash,
32 kB of peak activation memory, and 2.0 million multiply-accumulates per
inference (`docs/BUDGET.md`).

## What was done

Within a three-hour time box, the project trained two architecture families
(a depthwise-separable CNN and a dilated 1-D temporal convolution) at the two
widths of each that fit the budget, with three seeds and 12 epochs per run; ran
a two-factor ablation (no augmentation, 0.5 s input) from the best
configuration; quantized it to int8 with post-training quantization and
quantization-aware fine-tuning and exported it to ONNX; measured accuracy under
two background recordings held out from training at 10, 5, and 0 dB; and ran it
live on a laptop microphone. A silence leak between training and evaluation was
found and corrected for evaluation; the report gives corrected numbers and keeps
the original ones in an appendix.

## Figures

| Figure | Shows |
| --- | --- |
| [figures/sweep_corrected.pdf](figures/sweep_corrected.pdf) | Test accuracy against parameters and MACs, every seed a point, budget lines, Pareto frontier of medians (corrected test set). |
| [figures/ablation_corrected.pdf](figures/ablation_corrected.pdf) | No augmentation and 0.5 s input against the base, paired by seed (corrected test set). |
| [figures/robustness_corrected.pdf](figures/robustness_corrected.pdf) | int8 accuracy against held-out-noise SNR, one line per seed and the median, with silence and unknown shown separately. |
| [figures/demo_2.png](figures/demo_2.png) | Live microphone run with spoken keywords: smoothed posteriors and detections. |
| [figures/demo.png](figures/demo.png) | Live microphone run on room sound, and a file replay of ten test clips through the same code. |
| [figures/data_class_histogram.pdf](figures/data_class_histogram.pdf) | Class counts per split. |
| [figures/data_keyword_examples.pdf](figures/data_keyword_examples.pdf) | Waveform and log-mel features for one clip per keyword. |
| [figures/sweep.pdf](figures/sweep.pdf), [figures/ablation.pdf](figures/ablation.pdf) | The same plots on the original, leaked test set, kept for the record. |

## Layout

| Path | Contents |
| --- | --- |
| `src/kws/` | The Python package: features, data, models, training, quantization, budget accounting. |
| `scripts/` | Entry points: the queue worker, training, quantization and re-scoring, robustness, figures, the microphone demo, cluster sync. |
| `slurm/` | Batch scripts for the data job and the GPU and CPU queue workers. |
| `tests/` | Unit tests, some of which run on a 2,000-clip local subset of the data. |
| `results/` | Machine-readable outputs: run records, aggregated tables, manifests, schemas. |
| `figures/` | Figures generated from `results/` by scripts in `scripts/`. |
| `models/` | The int8 ONNX model used by the live demo. |
| `report/` | The report, its audit, and the audit's extracted number list. |
| `docs/` | The budget derivation and the delegation protocol for subagents. |
| `NOTES.md` | Running log of decisions, findings, and open problems. |

## Conventions

Every number, log, figure, and screenshot in this repository is real output of
code in this repository. Every configuration has three seeds; accuracies are
reported as the median with all three per-seed values, and figures show every
seed. Synthetic inputs (the silence class, mixed noise) are labeled as such.

## Reproduction

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/ruff check src scripts tests
```

Cluster steps are driven from the laptop through `scripts/sync.sh` and
`scripts/remote.sh <command>`, which assume an SSH alias `klone` that the user
has already authenticated. Training runs go through the queue in
`$KWS_ROOT/queue` drained by `slurm/worker.sbatch` (GPU) and
`slurm/worker_cpu.sbatch` (CPU).
