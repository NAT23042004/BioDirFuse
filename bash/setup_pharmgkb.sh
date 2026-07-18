#!/bin/bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG_PATH="configs/pharmgkb/default.yaml"

echo "Step 1: Downloading PharmGKB data..."
python3 scripts/preprocessing/pharmgkb/download_pharmgkb.py

echo "Step 2: Rebuilding PharmGKB splits with duplicate removal and deterministic stratified splitting..."
python3 scripts/preprocessing/pharmgkb/preprocess_pharmgkb.py

echo "Step 3: Dataset preprocessing completed. Existing training config remains at $CONFIG_PATH"
if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Missing config: $CONFIG_PATH" >&2
  exit 1
fi

echo
echo "PharmGKB setup complete."
echo
echo "Before training, run the pre-training verification step:"
echo "bash bash/pretrain_check_datasets.sh"
echo
echo "When you move to the target GPU machine, run training with:"
echo "python3 scripts/training/run.py --config $CONFIG_PATH --log-to-file"
