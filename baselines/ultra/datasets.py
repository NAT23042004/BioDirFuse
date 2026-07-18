"""Dataset registry shared by the runner and the bundle builder.

Dependency-free on purpose (no torch/pykeen imports) so build_bundles.py — which
runs under a plain interpreter with no ML deps — can import it without pulling the
whole stack. kge_data.py re-exports these names.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# CLI dataset name -> on-disk source directory.
DATASET_DIRS: Dict[str, str] = {
    "disgenet": "Disease-Gene",
    "stitch": "Protein-Chemical",
    "umls": "umls",
    "pharmgkb": "pharmgkb",
}

# Background-knowledge files folded into the training pool, with the per-file cap
# BioDirFuse applies via `max_BKG_triples` (-1 = no cap). Mirrors
# configs/<ds>/default.yaml. build_bundles.py applies the cap when copying; kge_data
# loads whatever the bundle ships.
BKG_SPEC: Dict[str, List[Tuple[str, int]]] = {
    "umls": [("background_knowledge/facts.txt", -1)],
    "disgenet": [
        ("background_knowledge/disease-drug.txt", 15000),
        ("background_knowledge/chemical-gene.txt", 15000),
    ],
    "stitch": [
        ("background_knowledge/disease-drug.txt", 10000),
        ("background_knowledge/disease-gene.txt", 10000),
    ],
    "pharmgkb": [],
}
