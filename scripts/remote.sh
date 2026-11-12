#!/usr/bin/env bash
# Run a command in the remote project directory with the project environment active.
# Usage: scripts/remote.sh <command ...>
# The command string is executed by the remote shell after env.sh has set PATH,
# KWS_DATA_DIR, KWS_CACHE_DIR, and KWS_RUNS_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/remote_env.sh
source "$HERE/scripts/remote_env.sh"
if [ "$#" -eq 0 ]; then
  echo "usage: scripts/remote.sh <command ...>" >&2
  exit 2
fi
ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" "source $REMOTE_ROOT/env.sh && cd $REMOTE_REPO && $*"
