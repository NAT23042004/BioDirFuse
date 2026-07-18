# Comparison baselines (KGE + CompGCN)

Fresh KGE/GNN baselines — **TransE, DistMult, ComplEx, RotatE, CompGCN** — run on the
*exact same splits and evaluation protocol* as BioDirFuse, so their numbers can drop
straight into the results table as a proper baseline field. See [`PLAN.md`](PLAN.md)
for the full rationale and locked decisions.

**Fresh runs, not literature numbers.** These are trained on *our* `data/*/train|valid|test.txt`
and evaluated with a vendored, byte-identical copy of
`src/biodirfuse/evaluation/metrics.py` — tail-only, filtered, min-rank, with MAP@k.
Never quote the related-work paper numbers here: the splits differ.

## Layout

```
baselines/
  PLAN.md              # design + locked decisions
  _template/           # canonical bundle (source of truth) — edit here, then rebuild
  build_bundles.py     # _template/ -> transe/ distmult/ complex/ rotate/ compgcn/
  collect_results.py   # merge per-bundle results/*.csv -> results_merged.csv
  <model>/             # generated, self-contained, scp-able bundles
```

## Workflow

```bash
# 1. build the shippable bundles from the template
python baselines/build_bundles.py                 # 5 models x 4 datasets
#   (or shard: --models transe complex   /   --datasets umls)

# 2. deploy a bundle to a VPS and run it (see the bundle's own README)
scp -r baselines/transe user@vps:~/
#   on the VPS, inside tmux:  cd transe && bash setup.sh && ./run.sh --all

# 3. bring the results/*.csv back, then merge for the paper
python3 baselines/collect_results.py              # -> baselines/merged/<dataset>_result.csv (+ results_all.csv)
```

Each `merged/<dataset>_result.csv` uses the same columns and `Split="Test"` convention
as `report/csv/<dataset>_result.csv`, so its rows append straight into the paper's
per-dataset result file (the dataset is encoded in the filename, not a column).

Each bundle is fully independent (its own `uv` env, runner, metrics, and data slice),
so the five models can run in parallel across different machines / GPU slots.

## Parity guarantees (why these rows are legitimate)

- **Same metrics code.** `metrics.py` is copied verbatim from BioDirFuse; MRR /
  Hits@{1,3,10,50} / MAP@{1,3,10,50} match key-for-key.
- **Same filtered, tail-only, min-rank protocol.** Reproduced in `_template/run.py`
  + `kge_data.py` (see `PLAN.md` parity reqs. 1–5).
- **Train-only vocab, unscoreable test triples dropped + logged** — the honest match
  to a KGE model's scoreable entity set.
- **Single seed** (`seed=2024`), matching the thesis's single-run protocol.

> Long runs go inside **tmux** on the VPS (SSH drops otherwise kill the job).
