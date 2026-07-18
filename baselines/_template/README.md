# BioDirFuse baseline bundle — `MODEL_NAME`

Self-contained runner for **one** knowledge-graph-completion baseline on the four
BioDirFuse datasets. It carries everything it needs — runner, vendored metrics, its
own `uv` environment, and copies of the split files — so it can be `scp`'d to a VPS
and run alone, with no access to the main repo or a sibling bundle.

PyKEEN does the **training**; **evaluation** runs through `metrics.py`, which is
byte-identical to `src/biodirfuse/evaluation/metrics.py`. That guarantees the
reported MRR / Hits@{1,3,10,50} / MAP@{1,3,10,50} are directly comparable to
BioDirFuse's own result rows (tail-only, filtered, min-rank).

## Deploy + run (on the VPS)

```bash
# 1. copy this one folder over (nothing else is needed)
scp -r MODEL_NAME/  user@vps:~/            # or: tar czf MODEL_NAME.tgz MODEL_NAME/

# 2. build the isolated env from the committed lockfile
cd MODEL_NAME
bash setup.sh                              # uv sync --frozen

# 3. run — INSIDE tmux, because SSH drops kill foreground jobs
tmux new -s baselines                      # (or: tmux attach -t baselines)
./run.sh umls                              # smoke test (seconds)
./run.sh --all                             # all four datasets
#   detach with Ctrl-b then d;  re-attach later with: tmux attach -t baselines
```

Results are written to `results/MODEL_NAME_<dataset>.csv` with the exact columns of
`report/csv/*_result.csv`. Collect them back with the top-level
`baselines/collect_results.py`.

## Notes

- **tmux is not optional for long runs.** `./run.sh --all` and CompGCN take minutes;
  a dropped SSH session will otherwise abort the run.
- **Vocabulary is train-only.** valid/test triples referencing an entity/relation
  unseen in `train.txt` are dropped and the count is logged (a KGE model has no
  embedding for unseen ids — this is the honest match to BioDirFuse's scoreable set).
- **CUDA build.** `pyproject.toml` pins `torch==2.4.1` from the cu121 wheel index
  (fine on Ampere / RTX 3090). If the VPS driver needs a different CUDA, change the
  `pytorch-cu121` index URL to `.../whl/cu124` or `.../whl/cu118` and re-run
  `uv sync` (drop `--frozen` to re-resolve).
- **Overrides.** `./run.sh umls --dim 32 --epochs 100 --seed 7` etc. See `config.yaml`.
