#!/bin/bash
#SBATCH --job-name=kws-data
#SBATCH --account=stf
#SBATCH --partition=ckpt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/gscratch/scrubbed/%u/edge-kws/logs/%x-%j.out
# Download, verify, extract, subset, split, and cache the dataset. Every step is
# idempotent, so a requeue after preemption resumes where it stopped.
set -euo pipefail
source /gscratch/scrubbed/$USER/edge-kws/env.sh
cd /gscratch/scrubbed/$USER/edge-kws/repo
echo "job $SLURM_JOB_ID on $(hostname), restart count ${SLURM_RESTART_COUNT:-0}, $(date)"
OUT="$KWS_RUNS_DIR/data"
mkdir -p "$OUT"
ROOT="$KWS_DATA_DIR/speech_commands_v0.02"

python scripts/download_data.py --dest "$KWS_DATA_DIR" --manifest "$OUT/data_manifest.json"
if [ ! -f "$KWS_DATA_DIR/subset/subset_manifest.json" ]; then
  python scripts/make_subset.py --root "$ROOT" --out "$KWS_DATA_DIR/subset" --n 2000 --seed 0 \
    --parent-manifest "$OUT/data_manifest.json"
fi
cp "$KWS_DATA_DIR/subset/subset_manifest.json" "$OUT/subset_manifest.json"
python scripts/build_splits.py --root "$ROOT" --out "$KWS_DATA_DIR/splits.json" \
  --summary "$OUT/splits_summary.json" --seed 0
python scripts/cache_features.py --root "$ROOT" --splits "$KWS_DATA_DIR/splits.json" \
  --out "$KWS_CACHE_DIR/logmel40" --kind logmel --device cpu --batch-size 1024
cp "$KWS_CACHE_DIR/logmel40/meta.json" "$OUT/cache_meta.json"
du -sh "$KWS_DATA_DIR" "$KWS_CACHE_DIR" | tee "$OUT/disk_usage.txt"
echo "done $(date)"
