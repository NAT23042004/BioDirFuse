"""ULTRA ``TransductiveDataset`` subclasses for the biomedical splits.

Files are staged by ``prepare_data.py`` into ``ULTRA/kg-datasets/biodir_<ds>/raw/``,
so ``download`` is a no-op. ``delimiter="\\t"`` matches the tab-separated staged files
(entity/relation tokens are single tokens, but tab-splitting is robust regardless).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Make the cloned ULTRA package importable.
sys.path.insert(0, str(HERE / "ULTRA"))

from ultra.datasets import TransductiveDataset  # noqa: E402

ULTRA_ROOT = str(HERE / "ULTRA" / "kg-datasets")


class _BioDirBase(TransductiveDataset):
    delimiter = "\t"

    def download(self):  # raw files are staged locally by prepare_data.py
        for p in self.raw_paths:
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"{p} not staged. Run: python prepare_data.py --dataset "
                    f"{self.name.replace('biodir_', '')}"
                )


def _make(ds: str):
    return type(f"BioDir_{ds}", (_BioDirBase,), {"name": f"biodir_{ds}"})


DATASETS = {ds: _make(ds) for ds in ("umls", "disgenet", "stitch", "pharmgkb")}


def load_dataset(ds: str):
    """Instantiate (and process on first call) the ULTRA dataset for ``ds``.

    Returns the PyG dataset object; ``dataset[0]/[1]/[2]`` are train/valid/test Data
    graphs (each carries ``target_edge_index/type`` for its split, a shared
    train-graph ``edge_index/type``, and a ``relation_graph`` from the pre_transform).
    """
    if ds not in DATASETS:
        raise ValueError(f"Unknown dataset {ds!r}; choose from {sorted(DATASETS)}")
    return DATASETS[ds](root=ULTRA_ROOT)
