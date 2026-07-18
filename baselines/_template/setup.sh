#!/usr/bin/env bash
# Create the bundle's isolated environment from the committed lockfile.
# Run once after deploying the bundle to a VPS.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found. Install it first: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

# --frozen uses uv.lock exactly (reproducible). Drop --frozen to re-resolve.
if [ -f uv.lock ]; then
    uv sync --frozen
else
    uv sync
fi

echo "Environment ready. Run:  ./run.sh umls   (or ./run.sh --all)"
