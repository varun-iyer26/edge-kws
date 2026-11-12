#!/usr/bin/env bash
# Copy machine-readable run outputs from the remote runs directory into results/.
# Usage: scripts/pull_results.sh <remote-subdir> [<local-subdir>]
# Only small record files are pulled (JSON, CSV, TXT, log); checkpoints stay remote.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/remote_env.sh
source "$HERE/scripts/remote_env.sh"
SUB="${1:?remote subdirectory under runs/ required}"
DEST="$HERE/results/${2:-$SUB}"
mkdir -p "$DEST"
rsync -az --prune-empty-dirs \
  --include '*/' --include '*.json' --include '*.csv' --include '*.txt' --include '*.log' \
  --exclude '*' \
  -e "ssh ${SSH_OPTS[*]}" \
  "$REMOTE_HOST:$REMOTE_RUNS/$SUB/" "$DEST/"
echo "pulled $REMOTE_RUNS/$SUB -> $DEST"
