#!/bin/bash
#SBATCH --job-name=kws-worker-cpu
#SBATCH --account=stf
#SBATCH --partition=ckpt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/scrubbed/%u/edge-kws/logs/%x-%j.out
# CPU-only worker draining the same queue as slurm/worker.sbatch. Added on
# 2026-11-11 because ckpt-all had over a thousand GPU jobs pending and the GPU
# workers did not start within an hour; the sweep models (under 2M MACs per
# clip) train in fp32 on CPU. Thread counts follow the allocation so torch does
# not oversubscribe the node.
# Usage: sbatch slurm/worker_cpu.sbatch [extra worker.py args]
set -euo pipefail
source /gscratch/scrubbed/$USER/edge-kws/env.sh
cd /gscratch/scrubbed/$USER/edge-kws/repo
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "cpu worker job $SLURM_JOB_ID on $(hostname), $SLURM_CPUS_PER_TASK CPUs, restart ${SLURM_RESTART_COUNT:-0}, $(date)"
exec python scripts/worker.py "$@"
