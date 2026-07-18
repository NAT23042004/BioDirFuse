#!/usr/bin/env bash
# Thin wrapper around run.py inside the bundle's uv environment.
#   ./run.sh umls            # one dataset
#   ./run.sh --all           # all four datasets
#   ./run.sh disgenet --dim 32 --epochs 100
#
# Long runs (any --all, and CompGCN especially) should be launched inside tmux on a
# VPS so an SSH drop does not kill training:
#   tmux new -s baselines   # then run this; detach with Ctrl-b d
set -euo pipefail
cd "$(dirname "$0")"

if [ "$#" -eq 0 ]; then
    echo "Usage: ./run.sh <disgenet|stitch|umls|pharmgkb> [run.py flags]" >&2
    echo "       ./run.sh --all [run.py flags]" >&2
    exit 1
fi

if [ "$1" = "--all" ]; then
    shift
    exec uv run python run.py --all "$@"
else
    dataset="$1"
    shift
    exec uv run python run.py --dataset "$dataset" "$@"
fi
