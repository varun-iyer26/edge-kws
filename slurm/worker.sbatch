#!/bin/bash
#SBATCH --job-name=kws-worker
#SBATCH --account=stf
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --exclude=z3005,z3006
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/scrubbed/%u/edge-kws/logs/%x-%j.out
# One long-lived GPU worker that drains $KWS_ROOT/queue (see scripts/worker.py).
# Any idle GPU type on ckpt-all except the P100 nodes z3005 and z3006, whose
# compute capability 6.0 the installed torch build does not support.
# A preempted job is requeued under the same job id and resumes its own item.
# Usage: sbatch slurm/worker.sbatch [extra worker.py args]
set -euo pipefail
source /gscratch/scrubbed/$USER/edge-kws/env.sh
cd /gscratch/scrubbed/$USER/edge-kws/repo
echo "worker job $SLURM_JOB_ID on $(hostname), restart ${SLURM_RESTART_COUNT:-0}, $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
exec python scripts/worker.py "$@"
