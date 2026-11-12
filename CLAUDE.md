# edge-kws

Noise-robust keyword spotting at a microcontroller budget. Training runs on UW Hyak (klone) over SSH; analysis, quantization, the live demo, and the report run on this Mac. `NOTES.md` holds the current phase, decisions, and open problems; read it after any context reset.

## Invariants
- Every number, log, figure, and screenshot in this repo is real output of code in this repo. A failed run is recorded with its diagnosis, not hidden. Synthetic or augmented data is labeled as such wherever it appears.
- Report distributions, not bare means: per-seed values, min/median/max, every seed visible in figures. A mean appears only beside its spread. At least three seeds per configuration; say so wherever a number is quoted, since three seeds give wide intervals.
- Prose is plain American English in complete sentences, with no emojis. No personal names of people working on this project appear anywhere in the repo; published work, such as the dataset, is cited by its authors as usual.
- This project stands alone from other projects: it references no other research project, lab, or repository. Citing the dataset and its paper is required by the dataset's license and is the one exception.
- Credentials: never read `~/.ssh/*` key files, never type a password, never handle a Duo prompt. Cluster access goes only through the user's shared SSH connection (`ssh klone ...`), which the user authenticates in their own terminal.

## Cluster (UW Hyak, klone)
- Alias `klone` in `~/.ssh/config` with ControlMaster sharing. Liveness check: `ssh -o BatchMode=yes klone true`.
- No heavy compute on login nodes; all training through SLURM. `hyakalloc` lists accounts and partitions, `hyakstorage` lists quotas. Data, environments, and feature caches live under gscratch.
- Whole-project budget: about 15 GPU-hours and 20 GB, and a three-hour wall-clock time box for the whole study. Queue time is the enemy: keep long-lived worker jobs that pull training configs from a queue directory instead of submitting a job per run, and take any idle non-P100 GPU type on `ckpt-all` rather than waiting for a specific one.
- Wait on jobs with the Monitor tool or a background command that exits on completion, never a foreground sleep loop.

## Commands
- Tests: `python -m pytest -q`
- Lint: `ruff check src scripts tests`
- Remote sync and run: `scripts/sync.sh`, `scripts/remote.sh <cmd>` (created in Phase 0)

## Repository
- Private GitHub repository `edge-kws` under the user's account; commit and push at every phase boundary. It stays private.
- `results/` holds machine-readable outputs; `report/README.md` cites every number by file path.
