"""Stage the biomedical splits into ULTRA's expected raw-file layout, honoring the
baseline parity protocol (PLAN.md reqs 0/4).

For each dataset we write ``ULTRA/kg-datasets/biodir_<ds>/raw/{train,valid,test}.txt``
as tab-separated ``head<TAB>relation<TAB>tail`` (ULTRA reads head/rel/tail order):

- ``train.txt`` = train ∪ background_knowledge, with the same per-file caps + seeded
  sub-sample as the PyKEEN bundles (``kge_data._read_bkg_triples``) → the Req-0 pool.
- ``valid.txt`` / ``test.txt`` = the forward split triples verbatim.

ULTRA's ``TransductiveDataset.process`` then builds the entity/relation vocab over
train∪bkg∪valid∪test (full vocab, Req 4; valid/test-only entities registered), uses
train∪bkg (+ auto inverse edges) as the message-passing graph, and keeps
``target_edge_*`` forward-only. Dependency-light (numpy only); no torch/pykeen.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from datasets import BKG_SPEC, DATASET_DIRS

HERE = Path(__file__).resolve().parent
# Canonical repo data dir (this bundle runs locally on the training box).
REPO_DATA = HERE.parent.parent / "data"
# ULTRA reads datasets from <root>/<name>/raw/ ; we use ULTRA/kg-datasets/.
ULTRA_ROOT = HERE / "ULTRA" / "kg-datasets"
SEED = 2024
SPLIT_FILES = ("train.txt", "valid.txt", "test.txt")


def _read_triples(path: Path) -> np.ndarray:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) != 3:
                raise ValueError(f"Expected 3 columns, got {len(parts)} in {path}: {line!r}")
            rows.append(parts)
    return np.array(rows, dtype=str) if rows else np.empty((0, 3), dtype=str)


# The PyKEEN/GNN bundles trained on the capped BKG produced by build_bundles.copy_bkg
# (a fixed stdlib random.Random(2024) sub-sample, frozen into each bundle's data/).
# ULTRA MUST use the *identical* subset for a fair comparison, so we read those already
# -capped bundle files directly instead of re-sampling the full repo files (which, with
# a different RNG, would pick a different subset on disgenet/stitch → non-comparable).
_REF_BUNDLES = ("transe", "distmult", "complex", "rotate", "compgcn", "cpn3", "rgcn")


def _capped_bkg_dir(dataset: str) -> Path | None:
    for b in _REF_BUNDLES:
        d = HERE.parent / b / "data" / DATASET_DIRS[dataset]
        if d.is_dir():
            return d
    return None


def _read_bkg(dataset: str, data_dir: Path) -> np.ndarray:
    """Background-knowledge pool — read the SAME already-capped files the KGE/GNN
    bundles trained on (byte-identical subset), not a fresh re-sample of the full files."""
    specs = BKG_SPEC.get(dataset, [])
    if not specs:
        return np.empty((0, 3), dtype=str)
    capped_dir = _capped_bkg_dir(dataset)
    if capped_dir is None:
        raise FileNotFoundError(
            "No built bundle found to source the capped BKG from — run "
            "`python3 build_bundles.py` first so ULTRA uses the identical BKG subset."
        )
    parts = []
    for relpath, _cap in specs:
        fpath = capped_dir / relpath  # already capped by build_bundles — read whole
        if not fpath.exists():
            continue
        parts.append(_read_triples(fpath))
    return np.concatenate(parts, axis=0) if parts else np.empty((0, 3), dtype=str)


def _write(path: Path, triples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for h, r, t in triples:
            fh.write(f"{h}\t{r}\t{t}\n")


def prepare(dataset: str) -> None:
    data_dir = REPO_DATA / DATASET_DIRS[dataset]
    raw = ULTRA_ROOT / f"biodir_{dataset}" / "raw"
    train = _read_triples(data_dir / "train.txt")
    bkg = _read_bkg(dataset, data_dir)
    pool = np.concatenate([train, bkg], axis=0) if len(bkg) else train
    valid = _read_triples(data_dir / "valid.txt")
    test = _read_triples(data_dir / "test.txt")
    _write(raw / "train.txt", pool)
    _write(raw / "valid.txt", valid)
    _write(raw / "test.txt", test)
    # ULTRA caches processed/data.pt keyed only on the class; stale cache would ignore
    # a re-stage. Clear it so process() re-runs on the new raw files.
    processed = ULTRA_ROOT / f"biodir_{dataset}" / "processed"
    for p in processed.glob("*.pt"):
        p.unlink()
    print(
        f"{dataset}: train {len(train)} + bkg {len(bkg)} = pool {len(pool)} | "
        f"valid {len(valid)} | test {len(test)}  ->  {raw}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage splits into ULTRA raw layout (parity pool).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset", choices=sorted(DATASET_DIRS))
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()
    for ds in (sorted(DATASET_DIRS) if args.all else [args.dataset]):
        prepare(ds)


if __name__ == "__main__":
    main()
