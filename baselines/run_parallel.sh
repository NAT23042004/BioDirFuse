#!/usr/bin/env bash
# Fan out the baseline bundles across tmux windows on ONE machine.
#
# The four KGE models are tiny (dim=200 over small graphs, well under 1 GB VRAM
# each), so they co-run happily on a single 24 GB GPU. CompGCN is the only baseline
# that actually saturates the GPU, so it gets its own window and is meant to run on
# its own (start it after the KGE group finishes, or on a separate machine).
#
# Usage:
#   ./run_parallel.sh                 # KGE group + compgcn, all four datasets
#   ./run_parallel.sh umls            # single dataset across all models
#   RUN_ARGS="--dim 32" ./run_parallel.sh umls
#
# All windows share ONE venv (via run_local.sh) — built once up front — so there is
# no per-bundle `uv sync` and PyTorch is downloaded only once. Detach with Ctrl-b d;
# re-attach with: tmux attach -t baselines
set -euo pipefail
cd "$(dirname "$0")"

SESSION="baselines"
KGE_MODELS=(transe distmult complex rotate)
GNN_MODELS=(compgcn)

# Dataset selector: a name -> "<name>", nothing -> "--all".
if [ "$#" -ge 1 ]; then
    TARGET="$1"; shift
else
    TARGET="--all"
fi
EXTRA="${RUN_ARGS:-}"

if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux not found. Install it (apt-get install -y tmux) or run bundles manually." >&2
    exit 1
fi

# (Re)build all bundles for exactly the datasets we're about to run, so a bundle
# built earlier with a different dataset subset can't leave panes crashing on a
# missing data slice. build_bundles.py preserves any existing results/ across the
# rebuild, so this is safe to run repeatedly.
ALL_MODELS=("${KGE_MODELS[@]}" "${GNN_MODELS[@]}")
if [ "$TARGET" = "--all" ]; then
    echo "Building bundles ${ALL_MODELS[*]} for all datasets..."
    python3 build_bundles.py --models "${ALL_MODELS[@]}"
else
    echo "Building bundles ${ALL_MODELS[*]} for dataset '$TARGET'..."
    python3 build_bundles.py --models "${ALL_MODELS[@]}" --datasets "$TARGET"
fi

# Build the shared venv once (downloads PyTorch a single time) BEFORE fanning out,
# so the tmux windows don't race on materializing it.
echo "Ensuring shared venv..."
./run_local.sh --build

launch_cmd() {
    # $1 = model bundle; run via the shared venv, keep the pane open on exit.
    local m="$1"
    echo "cd '$PWD' && ./run_local.sh $m $TARGET $EXTRA; echo; echo '[$m DONE]'; exec bash"
}

tmux has-session -t "$SESSION" 2>/dev/null && {
    echo "tmux session '$SESSION' already exists. Attach with: tmux attach -t $SESSION" >&2
    exit 1
}

# First window: the KGE group, each model in its own window (they share the GPU).
first=1
for m in "${KGE_MODELS[@]}"; do
    if [ "$first" -eq 1 ]; then
        tmux new-session -d -s "$SESSION" -n "$m" "$(launch_cmd "$m")"
        first=0
    else
        tmux new-window -t "$SESSION" -n "$m" "$(launch_cmd "$m")"
    fi
done

# CompGCN in its own window (heavy; run it alone or on another box).
for m in "${GNN_MODELS[@]}"; do
    tmux new-window -t "$SESSION" -n "$m" "$(launch_cmd "$m")"
done

echo "Launched ${#KGE_MODELS[@]} KGE + ${#GNN_MODELS[@]} GNN windows in tmux session '$SESSION'."
echo "Target: $TARGET ${EXTRA:+(extra: $EXTRA)}"
echo "Attach:  tmux attach -t $SESSION   (Ctrl-b <number> to switch windows, Ctrl-b d to detach)"
