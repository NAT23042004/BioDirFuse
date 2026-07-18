set -uo pipefail
cd "$(dirname "$0")"; mkdir -p logs
pids=()
for m in transe distmult complex rotate; do
  ./run_local.sh $m --all --dim 32 > logs/${m}_dim32.log 2>&1 &
  pids+=($!); echo "started $m dim=32 (pid $!)"
done
for p in "${pids[@]}"; do wait "$p" || echo "a KGE dim32 run failed"; done
echo "DIM32 KGE SWEEP DONE"; python3 collect_results.py >/dev/null 2>&1 || true
