#!/usr/bin/env bash
# Unix (Linux/macOS) convenience wrapper around `uv sync`. Pass the PyTorch extra(s)
# to install; defaults to CPU. Examples:
#   bash bash/setup.sh             # CPU — any Unix, incl. macOS
#   bash bash/setup.sh cu121       # GPU — CUDA 12.1
#   bash bash/setup.sh cu121 dev   # GPU + dev tools (pytest, ruff)
# Windows-native has no bash: run `uv sync --extra cu121` (or `--extra cpu`) directly.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

extras=("${@:-cpu}")
args=()
for extra in "${extras[@]}"; do
  args+=(--extra "$extra")
done

echo "+ uv sync ${args[*]}"
exec uv sync "${args[@]}"
