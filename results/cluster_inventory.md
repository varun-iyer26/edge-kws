# Cluster inventory

Collected 2026-11-11 from the klone login node and one probe job, before any
training. Account names in paths are written as `$USER`. Every table below is
the verbatim output of the command named above it, trimmed only to the
partitions this project can use.

## Accounts and partitions (`hyakalloc`)

```
        Account resources available to user: $USER
╭─────────┬─────────────────┬──────┬────────┬──────┬───────╮
│ ACCOUNT │ PARTITION       │ CPUS │ MEMORY │ GPUS │       │
├─────────┼─────────────────┼──────┼────────┼──────┼───────┤
│     stf │         compute │  680 │  3205G │    0 │ TOTAL │
│         │                 │  680 │  2609G │    0 │  USED │
│         │                 │    0 │   596G │    0 │  FREE │
├─────────┼─────────────────┼──────┼────────┼──────┼───────┤
│     stf │ compute-hugemem │  120 │  2266G │    0 │ TOTAL │
│         │                 │  118 │   963G │    0 │  USED │
│         │                 │    2 │  1303G │    0 │  FREE │
├─────────┼─────────────────┼──────┼────────┼──────┼───────┤
│     stf │          cpu-g2 │  640 │  5038G │    0 │ TOTAL │
│         │                 │  640 │  3161G │    0 │  USED │
│         │                 │    0 │  1877G │    0 │  FREE │
├─────────┼─────────────────┼──────┼────────┼──────┼───────┤
│     stf │    cpu-g2-mem2x │  192 │  3023G │    0 │ TOTAL │
│         │                 │  189 │  1328G │    0 │  USED │
│         │                 │    3 │  1695G │    0 │  FREE │
├─────────┼─────────────────┼──────┼────────┼──────┼───────┤
│     stf │         gpu-l40 │  128 │  1511G │    8 │ TOTAL │
│         │                 │   48 │  1504G │    8 │  USED │
│         │                 │   80 │     7G │    0 │  FREE │
├─────────┼─────────────────┼──────┼────────┼──────┼───────┤
│     stf │        gpu-l40s │  160 │  1889G │   10 │ TOTAL │
│         │                 │  112 │  1817G │   10 │  USED │
│         │                 │   48 │    72G │    0 │  FREE │
╰─────────┴─────────────────┴──────┴────────┴──────┴───────╯
 Checkpoint Resources
╭───────┬──────┬──────╮
│       │ CPUS │ GPUS │
├───────┼──────┼──────┤
│ Idle: │  668 │   21 │
╰───────┴──────┴──────╯
```

The account's own GPU partitions (`gpu-l40`, `gpu-l40s`) were fully occupied
at collection time, so all training uses the preemptible checkpoint partitions
with `--requeue` and checkpoint-restart in the training loop.

## Storage (`hyakstorage`)

```
                      Usage report for $HOME
╭───────────────────┬────────────────────────────┬─────────────────────────────╮
│                   │ Disk Usage                 │ Files Usage                 │
├───────────────────┼────────────────────────────┼─────────────────────────────┤
│ Total:            │ 0GB / 10GB                 │ 17 / 256000 files           │
│                   │ 0%                         │ 0%                          │
╰───────────────────┴────────────────────────────┴─────────────────────────────╯
                      Usage report for /mmfs1/gscratch/stf
╭───────────────────┬────────────────────────────┬─────────────────────────────╮
│                   │ Disk Usage                 │ Files Usage                 │
├───────────────────┼────────────────────────────┼─────────────────────────────┤
│ Total:            │ 60309GB / 61440GB          │ 57127486 / 60000000 files   │
│                   │ 98%                        │ 95%                         │
│ My usage:         │ 2GB                        │ 3248 files                  │
╰───────────────────┴────────────────────────────┴─────────────────────────────╯
```

The group allocation `/gscratch/stf` is 98 percent full by bytes and 95
percent full by file count, with other users writing to it, so a 20 GB project
there risks failing mid-job on a full file system. The project therefore lives
under `/gscratch/scrubbed/$USER/edge-kws`, a scratch area without a quota
whose files are purged after 21 days without access. Everything there (data,
environment, feature caches, checkpoints) is regenerable from this repository,
and run records are synced back into `results/` after every job.

Project paths on the cluster:

| Purpose | Path |
| --- | --- |
| Repository mirror | `/gscratch/scrubbed/$USER/edge-kws/repo` |
| Raw dataset and splits | `/gscratch/scrubbed/$USER/edge-kws/data` |
| Feature caches | `/gscratch/scrubbed/$USER/edge-kws/cache` |
| Run records and checkpoints | `/gscratch/scrubbed/$USER/edge-kws/runs` |
| SLURM output streams | `/gscratch/scrubbed/$USER/edge-kws/logs` |
| Python environment and tools | `/gscratch/scrubbed/$USER/edge-kws/{venv,tools}` |

## Partitions (`sinfo -o "%P %a %l %D %G %m %c %N"`, usable rows)

```
PARTITION AVAIL TIMELIMIT NODES GRES MEMORY CPUS NODELIST
gpu-l40 up infinite 15 gpu:l40:8 1547264 128 g[3090-3099,3115-3119]
gpu-l40s up infinite 25 gpu:l40s:8 1547264 128 g[3100-3114,3120-3124,3133-3137]
ckpt* up infinite 5 gpu:2080ti:8 385024 40 g[3004,3006,3015-3016,3027]
ckpt* up infinite 9 gpu:rtx6k:8 385024 40 g[3026,3030-3037]
ckpt* up infinite 27 gpu:a40:8 1030168 52 g[3043-3047,3050-3054,3057,3060-3067,3070-3077]
ckpt* up infinite 1 gpu:2080ti:4 191488 40 z3001
ckpt* up infinite 2 gpu:p100:4 1030168 56 z[3005-3006]
ckpt* up infinite 8 gpu:a100:8 772096+ 52 g[3080-3087]
ckpt* up infinite 387 (null) 192512+ 40+ n[3000-3143,3192-3431],z[3007-3009]
ckpt-all up infinite 15 gpu:l40:8 1547264 128 g[3090-3099,3115-3119]
ckpt-all up infinite 25 gpu:l40s:8 1547264 128 g[3100-3114,3120-3124,3133-3137]
ckpt-all up infinite 8 gpu:h200:8 2321408 128 g[3125-3132]
ckpt-g2 up infinite 15 gpu:l40:8 1547264 128 g[3090-3099,3115-3119]
ckpt-g2 up infinite 25 gpu:l40s:8 1547264 128 g[3100-3114,3120-3124,3133-3137]
ckpt-g2 up infinite 8 gpu:h200:8 2321408 128 g[3125-3132]
ckpt-g2 up infinite 72 (null) 1547264+ 192 n[3432-3503]
```

`ckpt-all` is the union of the `ckpt` and `ckpt-g2` GPU pools (RTX 2080 Ti,
RTX 6000, A40, A100, L40, L40S, H200, P100) and is the partition the sweep
uses. The two P100 nodes `z[3005-3006]` are excluded from every job because
current PyTorch CUDA wheels no longer include kernels for compute capability
6.0. RTX 2080 Ti nodes do not support bfloat16, so the training loop falls back
to float16 with dynamic loss scaling when `torch.cuda.is_bf16_supported()` is
false, and the run record stores which path was taken.

## GPU node probe (`srun -p ckpt -A stf --gpus=1 ... nvidia-smi`)

Job 43161462 landed on `z3005`:

```
name, driver_version, memory.total [MiB], compute_cap
Tesla P100-PCIE-16GB, 580.196.07, 16384 MiB, 6.0
| NVIDIA-SMI 580.196.07             Driver Version: 580.196.07     CUDA Version: 13.0     |
NAME="Rocky Linux"
VERSION="8.10 (Green Obsidian)"
Model name:          Intel(R) Xeon(R) Gold 6330 CPU @ 2.00GHz
```

Driver 580.196.07 supports CUDA runtimes up to 13.0, so the torch CUDA wheel
installed below runs on every GPU node with this driver. Per-run GPU model,
driver, and CUDA runtime are recorded in each run's JSON record, since the
checkpoint partition is heterogeneous.

## Software on the login node

- Operating system: Rocky Linux 8.10; system Python 3.6.8 (too old; unused).
- `apptainer` and `singularity` present; not used.
- Lmod CUDA modules: 11.2.2 through 13.4.2 (default 12.4.1). Not needed,
  because the torch wheel bundles its own CUDA runtime libraries; only the
  driver is taken from the node.
- No conda on the login node; the project installs `uv` and a standalone
  CPython 3.11 under its own tools directory instead (no changes to the home
  directory or shell startup files).

## Remote Python environment (`scripts/setup_remote.sh`, 2026-11-11)

CPython 3.12.16 (standalone build managed by `uv` 0.13.7) in a virtual
environment under the project tree; 8.2 GB on disk, almost all of it the CUDA
runtime libraries that the torch wheel depends on. `uv pip freeze`:

```
attrs==26.1.0
cffi==2.1.1
contourpy==1.4.0
cuda-bindings==13.5.0
cuda-pathfinder==1.8.6
cuda-toolkit==13.2.2
cycler==0.12.1
filelock==4.2.10
flatbuffers==25.12.19
fonttools==4.68.0
fsspec==2026.9.0
iniconfig==2.3.1
jinja2==3.1.6
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
kiwisolver==1.5.1
markupsafe==3.0.4
matplotlib==3.11.2
ml-dtypes==0.6.0
mpmath==1.3.0
networkx==3.7
numpy==2.5.4
nvidia-cublas==13.4.1.3
nvidia-cuda-cccl==13.3.5.0.6
nvidia-cuda-cupti==13.2.86
nvidia-cuda-nvrtc==13.2.86
nvidia-cuda-runtime==13.2.86
nvidia-cudnn-cu13==9.26.0.51
nvidia-cufft==12.2.0.57
nvidia-cufile==1.17.1.22
nvidia-cusolver==12.2.0.11
nvidia-cusparse==12.7.10.12
nvidia-cusparselt-cu13==0.8.1
nvidia-nccl-cu13==2.30.7
nvidia-nvjitlink==13.5.37
nvidia-nvshmem-cu13==3.7.2
nvidia-nvtx==13.2.86
onnx==1.23.2
onnxruntime==1.31.1
packaging==26.3
pillow==13.0.0
pluggy==1.7.0
protobuf==7.36.2
pycparser==3.12
pygments==2.21.0
pyparsing==3.3.3
pytest==9.2.0
python-dateutil==4.0.0
referencing==0.37.0
rpds-py==2026.9.1
ruff==0.17.4
scipy==1.18.1
setuptools==84.2.1
soundfile==0.14.0
sympy==1.14.0
torch==2.15.0
triton==3.9.0
typing-extensions==4.16.0
tzdata==2026.6
torch.version.cuda 13.2 cudnn 92600
```
