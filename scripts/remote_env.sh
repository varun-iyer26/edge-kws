#!/usr/bin/env bash
# Remote locations shared by sync.sh, remote.sh, and pull_results.sh.
# The remote shell expands $USER, so no account name is stored in the repository.
# Everything under REMOTE_ROOT is regenerable from this repository; the scrubbed
# file system purges files not accessed for 21 days, which suits a project that
# runs for days and syncs its results back into results/ here.
REMOTE_HOST="klone"
REMOTE_ROOT='/gscratch/scrubbed/$USER/edge-kws'
REMOTE_REPO="$REMOTE_ROOT/repo"
REMOTE_RUNS="$REMOTE_ROOT/runs"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=15)
