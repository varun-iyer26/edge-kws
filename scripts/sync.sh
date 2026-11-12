#!/usr/bin/env bash
# Mirror this repository into the remote project directory.
# Data, environments, caches, checkpoints, and git internals are excluded; the
# remote copy is a pure mirror, so --delete keeps it identical to the laptop.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/remote_env.sh
source "$HERE/scripts/remote_env.sh"
rsync -az --delete \
  --exclude '.git/' --exclude '.venv/' --exclude 'data/' --exclude 'cache/' \
  --exclude 'checkpoints/' --exclude '__pycache__/' --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' --exclude '*.egg-info/' --exclude '.DS_Store' \
  -e "ssh ${SSH_OPTS[*]}" \
  "$HERE/" "$REMOTE_HOST:$REMOTE_REPO/"
echo "synced to $REMOTE_HOST:$REMOTE_REPO"
