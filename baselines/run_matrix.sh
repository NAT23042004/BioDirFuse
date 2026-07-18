#!/usr/bin/env bash
# Run the full baseline matrix on ONE GPU, memory-safely.
#
# Phase 1: the four KGE models run concurrently (light with the big-dataset batch
#          caps in config.yaml — together they fit in ~24 GB).
# Phase 2: CompGCN runs alone (it is the memory hog — ~12 GB on DisGeNET — so it must
#          not share the GPU with the KGE group).
#
# Per-model logs go to logs/<model>.log. Launch inside tmux so an SSH drop can't kill
# it:  tmux new -s matrix -d 'cd baselines && ./run_matrix.sh'   (then tmux attach -t matrix)
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs

TARGET="${1:---all}"          # --all (default) or a single dataset name
KGE=(transe distmult complex rotate)

echo "[$(date +%H:%M:%S)] Phase 1: KGE group (${KGE[*]}) concurrent on target '$TARGET'"
pids=()
for m in "${KGE[@]}"; do
    ./run_local.sh "$m" "$TARGET" >"logs/$m.log" 2>&1 &
    pids+=($!)
    echo "  started $m (pid $!) -> logs/$m.log"
done

fail=0
for i in "${!KGE[@]}"; do
    if wait "${pids[$i]}"; then
        echo "[$(date +%H:%M:%S)] ${KGE[$i]} finished OK"
    else
        echo "[$(date +%H:%M:%S)] ${KGE[$i]} FAILED (see logs/${KGE[$i]}.log)"; fail=1
    fi
done

echo "[$(date +%H:%M:%S)] Phase 2: CompGCN alone on target '$TARGET'"
if ./run_local.sh compgcn "$TARGET" >logs/compgcn.log 2>&1; then
    echo "[$(date +%H:%M:%S)] compgcn finished OK"
else
    echo "[$(date +%H:%M:%S)] compgcn FAILED (see logs/compgcn.log)"; fail=1
fi

echo "[$(date +%H:%M:%S)] Matrix done. Collecting results..."
python3 collect_results.py || true
[ "$fail" -eq 0 ] && echo "ALL MODELS OK" || echo "SOME MODELS FAILED — check logs/"
