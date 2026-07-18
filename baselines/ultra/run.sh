#!/usr/bin/env bash
# Run the ULTRA baseline (parity eval). Env built by setup.sh; data staged by prepare_data.py.
#   ./run.sh --dataset umls              # zero-shot on one dataset
#   ./run.sh --all                       # zero-shot on all 4
#   ./run.sh --all --finetune 10         # fine-tune 10 epochs then eval
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
# Fragmentation-safe GPU sharing with the concurrently-running CompGCN/KGE jobs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec .venv-ultra/bin/python ultra_run.py "$@"
