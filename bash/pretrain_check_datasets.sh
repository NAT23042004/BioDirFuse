#!/bin/bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

AUDIT_DIR="audits"

echo "Running dataset audits for all configured datasets..."
python3 scripts/analysis/audit_dataset_splits.py --output-dir "$AUDIT_DIR"

python3 - <<'PY'
import json
from pathlib import Path
import sys

audit_dir = Path("audits")
audit_paths = sorted(audit_dir.glob("*_audit.json"))
if not audit_paths:
    print("No audit files were generated.", file=sys.stderr)
    sys.exit(1)

failed = False
for path in audit_paths:
    data = json.loads(path.read_text(encoding="utf-8"))
    dataset_name = Path(data["dataset_dir"]).name
    duplicate_total = sum(split["duplicate_triples"] for split in data["splits"])
    exact_overlap_total = sum(data["exact_overlaps"].values())
    background_overlap_total = sum(data["background_exact_overlaps"].values())

    if duplicate_total != 0 or exact_overlap_total != 0 or background_overlap_total != 0:
        failed = True
        print(f"{dataset_name}: audit failed", file=sys.stderr)
        print(f"  duplicate_total={duplicate_total}", file=sys.stderr)
        print(f"  exact_overlap_total={exact_overlap_total}", file=sys.stderr)
        print(f"  background_overlap_total={background_overlap_total}", file=sys.stderr)
        continue

    print(f"{dataset_name}: audit passed")
    for split in data["splits"]:
        print(
            f"  {split['name']}: lines={split['lines']} unique={split['unique_triples']} duplicates={split['duplicate_triples']}"
        )
    for pair, count in sorted(data["exact_overlaps"].items()):
        print(f"  {pair}: exact_overlap={count}")

if failed:
    sys.exit(1)
PY

echo
echo "Audit reports written to: $AUDIT_DIR"
