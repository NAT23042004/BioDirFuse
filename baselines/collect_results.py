"""Merge per-bundle result CSVs into report/csv-ready tables.

Run after the bundles' result CSVs have been returned from the VPS(es):

    python3 baselines/collect_results.py                  # -> baselines/merged/
    python3 baselines/collect_results.py --out-dir /tmp/baselines_merged

Each bundle writes ``results/<model>_<dataset>_dim<d>_seed<s>.csv`` (one row, the
Test-split metrics). This script groups those by dataset and emits, per dataset, a
``<dataset>_result.csv`` whose columns and ``Split="Test"`` convention match
``report/csv/<dataset>_result.csv`` — so the baseline rows can be appended straight
into the paper's per-dataset result files (consumed by scripts/figures/*). It also
writes a single ``results_all.csv`` with a leading ``Dataset`` column for eyeballing.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent

# Dependency-free dataset registry (no pykeen import), shared with the runner/builder.
sys.path.insert(0, str(HERE / "_template"))
from datasets import DATASET_DIRS  # noqa: E402

CSV_COLUMNS = [
    "Method", "Module", "Config", "Split",
    "MRR", "H@1", "H@3", "H@10", "H@50",
    "MAP@1", "MAP@3", "MAP@10", "MAP@50",
]
_KNOWN_DATASETS = set(DATASET_DIRS)


def find_result_files() -> List[Path]:
    """Every results/*.csv under a bundle folder (skips _template and merged/)."""
    files: List[Path] = []
    for bundle in sorted(HERE.iterdir()):
        if not bundle.is_dir() or bundle.name.startswith("_") or bundle.name == "merged":
            continue
        results_dir = bundle / "results"
        if results_dir.is_dir():
            files.extend(sorted(results_dir.glob("*.csv")))
    return files


def dataset_of(path: Path) -> str | None:
    """Extract the dataset from `<model>_<dataset>_dim..._seed....csv` (dataset is a
    single token with no underscore)."""
    for token in path.stem.split("_"):
        if token in _KNOWN_DATASETS:
            return token
    return None


def dim_of(path: Path) -> str:
    """Extract the embedding dim (e.g. '32', '200', '64') from the filename token
    `dim<N>`. KGE models have both a dim=32 and dim=200 row per dataset; without this a
    consumer keying by Method would collide/double-count them."""
    for token in path.stem.split("_"):
        if token.startswith("dim") and token[3:].isdigit():
            return token[3:]
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge baseline result CSVs into report/csv-ready tables.")
    parser.add_argument("--out-dir", type=Path, default=HERE / "merged")
    args = parser.parse_args()

    files = find_result_files()
    if not files:
        print("No per-bundle results/*.csv found. Run the bundles first.")
        return 1

    by_dataset: Dict[str, List[dict]] = {}
    combined: List[dict] = []
    skipped = 0
    for path in files:
        dataset = dataset_of(path)
        if dataset is None:
            print(f"WARNING: cannot infer dataset from {path.name}; skipping.")
            skipped += 1
            continue
        dim = dim_of(path)
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                missing = [c for c in CSV_COLUMNS if c not in row]
                if missing:
                    print(f"WARNING: {path} missing columns {missing}; skipping.")
                    skipped += 1
                    continue
                clean = {"Dim": dim, **{c: row[c] for c in CSV_COLUMNS}}
                by_dataset.setdefault(dataset, []).append(clean)
                combined.append({"Dataset": dataset, **clean})

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Per-dataset files. A leading Dim column disambiguates the dim=32 vs dim=200 rows
    # (KGE models have both). When appending into report/csv/<dataset>_result.csv, pick
    # one Dim per model and drop the Dim column (the rest matches the report schema).
    per_dataset_cols = ["Dim"] + CSV_COLUMNS
    for dataset, rows in sorted(by_dataset.items()):
        out = args.out_dir / f"{dataset}_result.csv"
        with open(out, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=per_dataset_cols)
            writer.writeheader()
            writer.writerows(rows)
        print(f"  {out.relative_to(HERE)}  ({len(rows)} baseline rows)")

    # Combined overview with Dataset + Dim columns.
    all_out = args.out_dir / "results_all.csv"
    with open(all_out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Dataset", "Dim"] + CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(combined)

    print(
        f"Merged {len(combined)} rows across {len(by_dataset)} dataset(s) into {args.out_dir.relative_to(HERE.parent)}/"
        + (f"  ({skipped} skipped)" if skipped else "")
    )
    print("Append each merged/<dataset>_result.csv into report/csv/<dataset>_result.csv (Test rows).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
