#!/usr/bin/env bash
# Mirror this repository into the remote project directory.
# Data, environments, caches, checkpoints, and git internals are excluded; the
# remote copy is a pure mirror, so --delete keeps it identical to the laptop.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/remote_env.sh
source "$HERE/scripts/remote_env.sh"
# Leave the commit hash for run records; the mirror has no .git directory.
COMMIT="$(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "$HERE" status --porcelain 2>/dev/null)" ]; then COMMIT="$COMMIT-dirty"; fi
echo "$COMMIT" > "$HERE/.git_commit"
rsync -az --delete \
  --exclude '.git/' --exclude '.venv/' --exclude 'data/' --exclude 'cache/' \
  --exclude 'checkpoints/' --exclude '__pycache__/' --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' --exclude '*.egg-info/' --exclude '.DS_Store' \
  -e "ssh ${SSH_OPTS[*]}" \
  "$HERE/" "$REMOTE_HOST:$REMOTE_REPO/"
echo "synced to $REMOTE_HOST:$REMOTE_REPO"
