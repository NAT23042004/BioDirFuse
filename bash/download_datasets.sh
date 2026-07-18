#!/usr/bin/env bash
# Download and prepare ALL datasets used by BioDirFuse into data/:
#   - Disease-Gene / Protein-Chemical / UMLS : Hugging Face mirror, then move the
#     background-KG files from facts/ to background_knowledge/ (what the configs use).
#   - PharmGKB                               : PharmGKB's public API, then build the
#     deterministic train/valid/test split.
#
# Fail-fast: `set -e` aborts on any failure, and PharmGKB output is verified explicitly
# (its scripts log-and-return rather than exit non-zero). Retry-safe: every step is
# idempotent, so re-running is harmless.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# ---- 1/2  Hugging Face datasets: Disease-Gene / Protein-Chemical / UMLS ----
echo "[1/2] Downloading Disease-Gene / Protein-Chemical / UMLS from the Hugging Face Hub..."
uv run download_datasets.py

echo "      Standardizing layout (facts/ -> background_knowledge/)..."
# Move a dataset's downloaded facts/ dir into background_knowledge/. Idempotent: absent
# facts/ means it was already reorganized; a re-download's facts/ is merged into the
# existing background_knowledge/.
reorg_facts_dir() {
  local ds="$1"
  local src="data/${ds}/facts"
  local dst="data/${ds}/background_knowledge"
  if [ -d "$src" ]; then
    mkdir -p "$dst"
    mv "$src"/* "$dst"/
    rmdir "$src"
    echo "        ${ds}: facts/ -> background_knowledge/"
  else
    echo "        ${ds}: already organized"
  fi
}
reorg_facts_dir "Disease-Gene"
reorg_facts_dir "Protein-Chemical"

# UMLS downloads a single facts.txt at the dataset root.
if [ -f "data/umls/facts.txt" ]; then
  mkdir -p "data/umls/background_knowledge"
  mv "data/umls/facts.txt" "data/umls/background_knowledge/facts.txt"
  echo "        umls: facts.txt -> background_knowledge/facts.txt"
else
  echo "        umls: already organized"
fi

# ---- 2/2  PharmGKB: download from the PharmGKB API + build deterministic splits ----
echo "[2/2] Downloading and preprocessing PharmGKB..."
uv run python scripts/preprocessing/pharmgkb/download_pharmgkb.py
uv run python scripts/preprocessing/pharmgkb/preprocess_pharmgkb.py

# The scripts above raise on failure (set -e aborts before any stale data is reused);
# this final check is a safety net that the expected output was fully written.
for rel in raw/relationships.tsv entities.txt relations.txt train.txt valid.txt test.txt; do
  if [ ! -f "data/pharmgkb/${rel}" ]; then
    echo "ERROR: PharmGKB step did not produce data/pharmgkb/${rel}." >&2
    echo "       Is the PharmGKB API (https://api.pharmgkb.org) reachable?" >&2
    exit 1
  fi
done

echo "Done! data/ now has Disease-Gene, Protein-Chemical, UMLS, and PharmGKB"
echo "(the mock dataset is bundled and needs no download)."
