#!/usr/bin/env bash
# Deprecated. Cross-OS setup is now just:
#   uv sync --extra cu121   # GPU (Linux/Windows, CUDA 12.1)
#   uv sync --extra cpu     # CPU (any OS incl. macOS)
# See the README (Setup). This shim runs the CPU sync for convenience on Unix.
exec uv sync --extra cpu
