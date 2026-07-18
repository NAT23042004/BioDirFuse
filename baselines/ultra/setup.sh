#!/usr/bin/env bash
# Isolated environment for the ULTRA baseline (torch 2.1 + PyG 2.4 + rspmm kernel).
# Kept separate from the PyKEEN bundles' venv. Run once:  bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"   # nvcc for the rspmm JIT kernel
TORCH_WHL="https://download.pytorch.org/whl/cu121"
PYG_WHL="https://data.pyg.org/whl/torch-2.1.0+cu121.html"

# 1. clone ULTRA (pinned) if not already present — carries the pretrained ckpts in ckpts/
if [ ! -d ULTRA ]; then
    git clone https://github.com/DeepGraphLearning/ULTRA.git ULTRA
    git -C ULTRA checkout 427966a || true
fi

# 2. isolated venv
uv venv .venv-ultra --python 3.11
VPY=.venv-ultra/bin/python

# 3. torch 2.1.0 (cu121 — minor-compat with the host's CUDA 12.6 toolkit / 13.0 driver)
uv pip install --python "$VPY" torch==2.1.0 --index-url "$TORCH_WHL"
# 4. PyG stack — torch-scatter/sparse wheels MUST match torch-2.1.0+cu121 exactly
uv pip install --python "$VPY" torch-scatter torch-sparse --find-links "$PYG_WHL"
uv pip install --python "$VPY" torch-geometric==2.4.0 ninja easydict pyyaml numpy scipy

# 5. sanity + warm the rspmm CUDA kernel now (so a compile failure surfaces at setup, not mid-run)
"$VPY" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available in .venv-ultra'; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
"$VPY" -c "import sys; sys.path.insert(0,'ULTRA'); import ultra.models; print('ULTRA import + rspmm kernel OK')"
echo "ULTRA env ready. Checkpoints:"; ls -1 ULTRA/ckpts/
