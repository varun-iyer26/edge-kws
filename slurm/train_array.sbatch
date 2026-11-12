#!/bin/bash
#SBATCH --job-name=kws-train
#SBATCH --account=stf
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --exclude=z3005,z3006
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/scrubbed/%u/edge-kws/logs/%x-%A_%a.out
# One array task trains one (config, seed) line of a job list and resumes from
# its last checkpoint after a preemption, so a requeue costs at most one epoch.
# Usage: sbatch --array=0-<N-1>%<K> slurm/train_array.sbatch <group> <jobs-file> [extra train.py args]
set -euo pipefail
GROUP="$1"; JOBS="$2"; shift 2
source /gscratch/scrubbed/$USER/edge-kws/env.sh
cd /gscratch/scrubbed/$USER/edge-kws/repo
LINE="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBS")"
CONFIG="$(echo "$LINE" | awk '{print $1}')"
SEED="$(echo "$LINE" | awk '{print $2}')"
CFG_JSON="$(echo "$LINE" | awk '{print $3}')"
echo "task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID on $(hostname): $CONFIG seed $SEED, restart ${SLURM_RESTART_COUNT:-0}, $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
ARGS=(--seed "$SEED" --group "$GROUP"
      --runs-dir "$KWS_RUNS_DIR" --cache "$KWS_CACHE_DIR/logmel40"
      --data-root "$KWS_DATA_DIR/speech_commands_v0.02"
      --splits-summary "$KWS_RUNS_DIR/data/splits_summary.json")
if [ "$CFG_JSON" != "-" ]; then ARGS+=(--config-json "$CFG_JSON"); else ARGS+=(--config "$CONFIG"); fi
python scripts/train.py "${ARGS[@]}" "$@"
echo "task done $(date)"
