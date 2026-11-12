#!/usr/bin/env bash
# Build the remote project environment on gscratch. Idempotent: every step is
# skipped when its result already exists. Run from the laptop:
#   scripts/sync.sh && ssh klone bash -s < scripts/setup_remote.sh
# Nothing here touches the home directory or shell startup files; uv, its
# Python builds, its cache, and the virtual environment all live under ROOT.
set -euo pipefail
ROOT=/gscratch/scrubbed/$USER/edge-kws
REPO=$ROOT/repo
export UV_INSTALL_DIR="$ROOT/tools/uv" UV_NO_MODIFY_PATH=1
export UV_PYTHON_INSTALL_DIR="$ROOT/tools/python" UV_CACHE_DIR="$ROOT/tools/uv-cache"
mkdir -p "$ROOT"/{repo,data,cache,runs,tools,logs}

if [ ! -x "$UV_INSTALL_DIR/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
fi
UV="$UV_INSTALL_DIR/uv"
"$UV" python install 3.12 >/dev/null 2>&1 || true
if [ ! -x "$ROOT/venv/bin/python" ]; then
  "$UV" venv --python 3.12 "$ROOT/venv" >/dev/null
fi
"$UV" pip install --python "$ROOT/venv/bin/python" -r "$REPO/requirements-cluster.txt" >/dev/null

cat > "$ROOT/env.sh" <<ENV
# Sourced by scripts/remote.sh and by every SLURM batch script.
export KWS_ROOT="$ROOT"
export KWS_DATA_DIR="$ROOT/data"
export KWS_CACHE_DIR="$ROOT/cache"
export KWS_RUNS_DIR="$ROOT/runs"
export KWS_LOG_DIR="$ROOT/logs"
export PYTHONPATH="$REPO/src"
export PATH="$ROOT/venv/bin:$UV_INSTALL_DIR:\$PATH"
export UV_CACHE_DIR="$UV_CACHE_DIR"
export MPLBACKEND=Agg
ENV

source "$ROOT/env.sh"
echo "python: $(python --version 2>&1) at $(command -v python)"
python - <<'PY'
import torch, numpy, scipy, soundfile, onnx, onnxruntime, jsonschema
print("torch", torch.__version__, "cuda build", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("numpy", numpy.__version__, "scipy", scipy.__version__, "soundfile", soundfile.__version__)
print("onnx", onnx.__version__, "onnxruntime", onnxruntime.__version__)
PY
du -sh "$ROOT/venv" "$ROOT/tools" 2>/dev/null
echo "setup complete"
