#!/usr/bin/env bash
# Download the Disease-Gene / Protein-Chemical / UMLS datasets from the Hugging Face
# Hub and reorganize them into the on-disk layout the configs expect: background-KG
# files under background_knowledge/, not the facts/ folder download_datasets.py writes.
#
# Fail-fast: `set -e` aborts before the reorg (and before "Done!") if the download
# fails. Retry-safe: the reorg is idempotent, so re-running is harmless.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "Downloading datasets..."
uv run download_datasets.py

echo "Standardizing directory structure (facts/ -> background_knowledge/)..."

# Move a dataset's downloaded facts/ dir into background_knowledge/. Idempotent:
# absent facts/ means it was already reorganized; a re-download recreates facts/ and
# its contents are merged into the existing background_knowledge/.
reorg_facts_dir() {
  local ds="$1"
  local src="data/${ds}/facts"
  local dst="data/${ds}/background_knowledge"
  if [ -d "$src" ]; then
    mkdir -p "$dst"
    mv "$src"/* "$dst"/
    rmdir "$src"
    echo "  ${ds}: facts/ -> background_knowledge/"
  else
    echo "  ${ds}: already organized"
  fi
}

reorg_facts_dir "Disease-Gene"
reorg_facts_dir "Protein-Chemical"

# UMLS downloads a single facts.txt at the dataset root.
if [ -f "data/umls/facts.txt" ]; then
  mkdir -p "data/umls/background_knowledge"
  mv "data/umls/facts.txt" "data/umls/background_knowledge/facts.txt"
  echo "  umls: facts.txt -> background_knowledge/facts.txt"
else
  echo "  umls: already organized"
fi

echo "Done! Datasets are in data/ with the background_knowledge/ layout."
