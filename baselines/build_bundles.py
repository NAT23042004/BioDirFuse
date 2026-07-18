"""Generate the five self-contained baseline bundles from ``_template/``.

Each bundle is a full copy of ``_template/`` with its model name stamped into
``config.yaml`` and the needed dataset split files copied into ``data/``. The
generated folders (transe/, distmult/, complex/, rotate/, compgcn/) are the
shippable artifacts — any one can be ``scp``'d to a VPS and run alone.

    python baselines/build_bundles.py                     # all 5 models, all 4 datasets
    python baselines/build_bundles.py --models transe complex
    python baselines/build_bundles.py --datasets umls     # tiny bundles for a quick shard

Editing the harness once in ``_template/`` then rebuilding keeps all bundles in sync.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "_template"
# Repo data root (source of the split files). Bundles are portable AFTER build;
# only the builder needs the repo present.
REPO_DATA = HERE.parent / "data"

# Import the shared, dependency-free registry from the template (no pykeen needed).
sys.path.insert(0, str(TEMPLATE))
from datasets import BKG_SPEC, DATASET_DIRS  # noqa: E402

# Fixed seed so the BKG sub-sample (for capped files) is deterministic + committed.
BKG_SAMPLE_SEED = 2024

# PyKEEN model class name per bundle folder.
MODELS: Dict[str, str] = {
    "transe": "TransE",
    "distmult": "DistMult",
    "complex": "ComplEx",
    "rotate": "RotatE",
    "compgcn": "CompGCN",
    "cpn3": "CPN3",     # custom N3-regularized Canonical Polyadic (custom_models.py)
    "rgcn": "RGCN",
}

# Per-dataset split files copied into every bundle (background_knowledge handled
# separately, with caps, by copy_bkg).
SPLIT_FILES = ("train.txt", "valid.txt", "test.txt", "relations.txt")

# Template files copied verbatim into every bundle.
BUNDLE_FILES = (
    "run.py", "kge_data.py", "datasets.py", "metrics.py", "custom_models.py",
    "config.yaml", "pyproject.toml", "setup.sh", "run.sh", "README.md",
)


def stamp_config(text: str, model_class: str) -> str:
    """Replace the ``model:`` line in config.yaml with this bundle's model."""
    out_lines = []
    replaced = False
    for line in text.splitlines():
        if line.startswith("model:") and not replaced:
            out_lines.append(f"model: {model_class}")
            replaced = True
        else:
            out_lines.append(line)
    if not replaced:
        raise ValueError("config.yaml has no top-level `model:` line to stamp.")
    return "\n".join(out_lines) + "\n"


def copy_bkg(src: Path, dst: Path, dataset: str) -> None:
    """Copy each background-knowledge file for ``dataset``, applying its per-file cap
    (random sub-sample, fixed seed) so bundles stay small and reproducible. Mirrors
    BioDirFuse's ``_process_BKG_list`` per-file ``max_BKG_triples`` sampling."""
    rng = random.Random(BKG_SAMPLE_SEED)
    for relpath, cap in BKG_SPEC.get(dataset, []):
        src_file = src / relpath
        if not src_file.exists():
            raise FileNotFoundError(f"Missing BKG file {src_file} — cannot build {dataset} slice.")
        dst_file = dst / relpath
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        with open(src_file, encoding="utf-8") as handle:
            lines = [ln for ln in handle if ln.strip()]
        if cap != -1 and len(lines) > cap:
            lines = rng.sample(lines, cap)
        dst_file.write_text("".join(lines), encoding="utf-8")


def copy_data(bundle_dir: Path, datasets: List[str]) -> None:
    for ds in datasets:
        src = REPO_DATA / DATASET_DIRS[ds]
        dst = bundle_dir / "data" / DATASET_DIRS[ds]
        dst.mkdir(parents=True, exist_ok=True)
        for name in SPLIT_FILES:
            src_file = src / name
            if not src_file.exists():
                if name == "relations.txt":
                    continue  # optional; run.py does not require it
                raise FileNotFoundError(f"Missing {src_file} — cannot build {ds} slice.")
            shutil.copy2(src_file, dst / name)
        copy_bkg(src, dst, ds)


def build_bundle(model_key: str, model_class: str, datasets: List[str]) -> Path:
    bundle_dir = HERE / model_key
    # Preserve any previously-produced results across a rebuild (so re-running the
    # builder or run_parallel.sh never silently destroys collected result CSVs).
    stash = None
    if bundle_dir.exists():
        results_dir = bundle_dir / "results"
        if results_dir.is_dir() and any(results_dir.iterdir()):
            stash = HERE / f".{model_key}_results_stash"
            if stash.exists():
                shutil.rmtree(stash)
            shutil.move(str(results_dir), str(stash))
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)

    for name in BUNDLE_FILES:
        src = TEMPLATE / name
        if not src.exists():
            raise FileNotFoundError(f"Template file missing: {src}")
        if name == "config.yaml":
            (bundle_dir / name).write_text(stamp_config(src.read_text(), model_class), encoding="utf-8")
        else:
            shutil.copy2(src, bundle_dir / name)

    # Committed lockfile, if the template has been locked once.
    lock = TEMPLATE / "uv.lock"
    if lock.exists():
        shutil.copy2(lock, bundle_dir / "uv.lock")

    # Personalize the README heading with the model name.
    readme = bundle_dir / "README.md"
    readme.write_text(readme.read_text().replace("MODEL_NAME", model_key), encoding="utf-8")

    copy_data(bundle_dir, datasets)

    # Restore stashed results (or start fresh).
    results_dir = bundle_dir / "results"
    if stash is not None:
        shutil.move(str(stash), str(results_dir))
    else:
        results_dir.mkdir(exist_ok=True)
    return bundle_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Build self-contained baseline bundles.")
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS))
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASET_DIRS), default=sorted(DATASET_DIRS))
    args = parser.parse_args()

    for model_key in args.models:
        bundle = build_bundle(model_key, MODELS[model_key], args.datasets)
        print(f"Built {bundle.relative_to(HERE.parent)}  (datasets: {', '.join(args.datasets)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
