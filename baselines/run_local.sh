#!/usr/bin/env bash
# Run a baseline model using ONE shared venv — efficient on a SINGLE machine (no
# per-bundle `uv sync`, no redundant multi-GB PyTorch downloads, one 5 GB venv
# instead of five). All five bundles share identical dependencies, so this is safe.
#
#   ./run_local.sh transe umls           # one model, one dataset
#   ./run_local.sh complex --all         # one model, all datasets
#   ./run_local.sh rotate umls --dim 32  # extra run.py flags pass through
#
# For the scp-a-bundle-to-a-separate-VPS workflow, use each bundle's own
# setup.sh + run.sh instead (fully self-contained). This helper is a local
# convenience and is NOT copied into bundles.
set -euo pipefail
cd "$(dirname "$0")"
BASE="$(pwd)"
# The shared venv is the template project's own default .venv — built with a plain
# `uv sync` (exactly what the per-bundle setup.sh does), which reliably targets it.
SHARED="$BASE/_template/.venv"

# Persistent uv cache (the Vast image defaults to UV_NO_CACHE=1, which forces a full
# re-download every sync). Harmless if already set in the environment.
export UV_NO_CACHE=0
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/.uv-cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-hardlink}"

# Reduce CUDA fragmentation OOM when several models share the GPU.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

build_shared() {
    echo "Building shared venv (one-time; downloads PyTorch once into the cache)..."
    ( cd "$BASE/_template" && uv sync --frozen )
    echo "Shared venv ready at $SHARED"
}

# `--build` just materializes the shared venv (used by run_parallel.sh to build once
# before fanning out, so tmux windows don't race on it).
if [ "${1:-}" = "--build" ]; then
    [ -x "$SHARED/bin/python" ] && echo "Shared venv already present." || build_shared
    exit 0
fi

[ -x "$SHARED/bin/python" ] || build_shared

if [ "$#" -lt 1 ]; then
    echo "Usage: ./run_local.sh <transe|distmult|complex|rotate|compgcn> <dataset|--all> [run.py flags]" >&2
    exit 1
fi

MODEL="$1"; shift
if [ ! -d "$BASE/$MODEL" ]; then
    echo "Bundle '$MODEL' not found. Build it first: python3 build_bundles.py --models $MODEL" >&2
    exit 1
fi

TARGET="${1:---all}"
[ "$#" -ge 1 ] && shift || true

cd "$BASE/$MODEL"
if [ "$TARGET" = "--all" ]; then
    exec "$SHARED/bin/python" run.py --all "$@"
else
    exec "$SHARED/bin/python" run.py --dataset "$TARGET" "$@"
fi
