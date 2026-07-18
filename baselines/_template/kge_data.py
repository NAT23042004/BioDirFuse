"""Data loading and evaluation-tensor construction for the KGE/GNN baselines.

Standalone by design: imports nothing from ``biodirfuse`` or a sibling bundle. It
reproduces BioDirFuse's *evaluation* protocol so the vendored ``metrics.py``
(byte-identical to ``src/biodirfuse/evaluation/metrics.py``) yields directly
comparable numbers.

Parity decisions (corrected after code review — see baselines/PLAN.md):

* **Training pool = train ∪ background_knowledge.** BioDirFuse's real configs fold
  the ``background_knowledge/`` files into its training data
  (``DataLoader.combined_data = bkg ∪ train``), so a fair KGE baseline must train on
  the same pool — not on ``train.txt`` alone. Per-file caps mirror the configs'
  ``max_BKG_triples`` (umls: none; disgenet/stitch: 15000/10000 per file). pharmgkb
  has no background knowledge, so its pool is ``train.txt`` only.
* **Full vocabulary + full candidate set.** The entity/relation index is built over
  ``train ∪ bkg ∪ valid ∪ test`` (BioDirFuse likewise registers every entity it
  sees), so ranking runs over the same candidate set and **no test triples are
  dropped**. Valid/test-only entities get untrained embeddings and act as honest
  distractors — matching BioDirFuse, which holds a representation for every entity.
* **Tail-only queries, filtered by all known answers.** Test triples grouped by
  ``(head, relation)``; the filter set for a query is the union of tails over
  ``train ∪ bkg ∪ valid ∪ test`` — mirroring ``_load_query`` + ``_rebuild_filters``.
* **Forward relations only for scoring** (``create_inverse_triples=False``), except
  CompGCN, which needs PyKEEN inverse triples for message passing (analogous to
  BioDirFuse's internal reverse edges) — set per-model in config.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Shared, dependency-free registry (also imported by build_bundles.py).
from datasets import BKG_SPEC, DATASET_DIRS
from pykeen.triples import TriplesFactory

__all__ = ["BKG_SPEC", "DATASET_DIRS", "load_baseline_data", "resolve_data_dir"]

_SPLIT_FILES = ("train.txt", "valid.txt", "test.txt")
_GENERATED_RELATION_PREFIXES = ("rev_", "inv_")
_SELF_LOOP_RELATION = "self_loop"


@dataclass
class VocabStats:
    """Where the entity/relation vocabulary came from (for logging/transparency)."""

    n_entities: int
    n_relations: int
    n_train_triples: int
    n_bkg_triples: int
    n_valid_triples: int
    n_test_triples: int


@dataclass
class BaselineData:
    """Everything ``run.py`` needs to train and evaluate a single (model, dataset)."""

    training: TriplesFactory
    validation: TriplesFactory
    queries: np.ndarray  # (n_queries, 2) -> (head_id, relation_id)
    answers: List[np.ndarray]  # per-query array of true tail ids (test split)
    filters: Dict[Tuple[int, int], np.ndarray]  # (h, r) -> known tail ids (train+bkg+valid+test)
    num_entities: int
    vocab_stats: VocabStats


def _split_line(line: str) -> Tuple[str, str, str] | None:
    """Parse one triple line. Mirrors ``DataLoader._split_triple_line``."""
    line = line.strip()
    if not line:
        return None
    parts = [p.strip() for p in line.split("\t")] if "\t" in line else line.split()
    if len(parts) != 3:
        raise ValueError(f"Expected 3 columns, got {len(parts)}: {line!r}")
    head, relation, tail = parts
    return head, relation, tail


def _read_labeled_triples(path: Path) -> np.ndarray:
    """Read a ``h\\tr\\tt`` file into an (n, 3) array of strings."""
    rows: List[Tuple[str, str, str]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parsed = _split_line(line)
            if parsed is not None:
                rows.append(parsed)
    if not rows:
        return np.empty((0, 3), dtype=str)
    return np.array(rows, dtype=str)


def _read_bkg_triples(dataset: str, data_dir: Path, seed: int) -> np.ndarray:
    """Load + per-file-cap the background-knowledge triples for ``dataset``.

    Matches ``DataLoader._process_BKG_list``: each file is loaded and, if it exceeds
    its cap, randomly sampled down to the cap. Sampling is seeded so the pool is
    reproducible (BioDirFuse re-samples per run; a fixed sample is the reproducible
    fair analog).
    """
    specs = BKG_SPEC.get(dataset, [])
    if not specs:
        return np.empty((0, 3), dtype=str)

    rng = np.random.default_rng(seed)
    parts: List[np.ndarray] = []
    for relpath, cap in specs:
        fpath = data_dir / relpath
        if not fpath.exists():
            continue
        triples = _read_labeled_triples(fpath)
        if cap != -1 and len(triples) > cap:
            idx = rng.choice(len(triples), size=cap, replace=False)
            triples = triples[idx]
        parts.append(triples)

    if not parts:
        return np.empty((0, 3), dtype=str)
    return np.concatenate(parts, axis=0)


def _check_forward_only(relations) -> None:
    """Reject generated inverse / self-loop relation labels in the input, matching
    BioDirFuse's ``_register_relation`` guard (train/valid/test/bkg must be forward)."""
    for rel in relations:
        if rel == _SELF_LOOP_RELATION or rel.startswith(_GENERATED_RELATION_PREFIXES):
            raise ValueError(
                f"Relation '{rel}' looks like a generated inverse/self-loop label. "
                "Baseline input files must contain forward relations only."
            )


def _build_vocab(*arrays: np.ndarray) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Assign ids to every entity/relation seen across the given labeled arrays.

    Registration order is train, bkg, valid, test (deterministic) — BioDirFuse also
    registers entities from every split/BKG file it reads.
    """
    entity_to_id: Dict[str, int] = {}
    relation_to_id: Dict[str, int] = {}
    for arr in arrays:
        for head, relation, tail in arr:
            if head not in entity_to_id:
                entity_to_id[head] = len(entity_to_id)
            if relation not in relation_to_id:
                relation_to_id[relation] = len(relation_to_id)
            if tail not in entity_to_id:
                entity_to_id[tail] = len(entity_to_id)
    return entity_to_id, relation_to_id


def _map_to_ids(triples: np.ndarray, e2i: Dict[str, int], r2i: Dict[str, int]) -> np.ndarray:
    """Map labeled triples to ids. Every id is known (vocab covers all splits)."""
    if len(triples) == 0:
        return np.empty((0, 3), dtype=np.int64)
    return np.array(
        [(e2i[h], r2i[r], e2i[t]) for h, r, t in triples],
        dtype=np.int64,
    )


def _group_queries(test_hrt: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Group test triples by (head, relation). Mirrors ``DataLoader._load_query``."""
    query_to_answers: Dict[Tuple[int, int], List[int]] = {}
    for head, relation, tail in test_hrt:
        query_to_answers.setdefault((int(head), int(relation)), []).append(int(tail))
    if not query_to_answers:
        return np.empty((0, 2), dtype=np.int64), []
    queries = np.array(list(query_to_answers.keys()), dtype=np.int64)
    answers = [np.array(v, dtype=np.int64) for v in query_to_answers.values()]
    return queries, answers


def _build_filters(*id_triples: np.ndarray) -> Dict[Tuple[int, int], np.ndarray]:
    """Union of tails per (head, relation) across all id-triple arrays (filtered setting)."""
    acc: Dict[Tuple[int, int], set] = {}
    for triples in id_triples:
        for head, relation, tail in triples:
            acc.setdefault((int(head), int(relation)), set()).add(int(tail))
    return {key: np.fromiter(vals, dtype=np.int64, count=len(vals)) for key, vals in acc.items()}


def resolve_data_dir(dataset: str, data_root: Path) -> Path:
    """Resolve a CLI dataset name to its bundle-local ``data/<dir>/``."""
    if dataset not in DATASET_DIRS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {sorted(DATASET_DIRS)}.")
    path = data_root / DATASET_DIRS[dataset]
    if not path.is_dir():
        raise FileNotFoundError(
            f"Data directory {path} not found. Was the bundle built with this dataset's split copied in?"
        )
    for name in _SPLIT_FILES:
        if not (path / name).exists():
            raise FileNotFoundError(f"Missing {name} in {path}.")
    return path


def _as_long_tensor(arr: np.ndarray):
    import torch

    if len(arr) == 0:
        return torch.empty((0, 3), dtype=torch.long)
    return torch.from_numpy(np.ascontiguousarray(arr)).to(torch.long)


def load_baseline_data(
    dataset: str,
    data_root: Path,
    create_inverse_triples: bool = False,
    seed: int = 2024,
) -> BaselineData:
    """Load one dataset into training/validation factories + evaluation structures."""
    data_dir = resolve_data_dir(dataset, data_root)

    train_labeled = _read_labeled_triples(data_dir / "train.txt")
    valid_labeled = _read_labeled_triples(data_dir / "valid.txt")
    test_labeled = _read_labeled_triples(data_dir / "test.txt")
    bkg_labeled = _read_bkg_triples(dataset, data_dir, seed)
    if len(train_labeled) == 0:
        raise ValueError(f"No training triples found in {data_dir / 'train.txt'}.")

    for arr in (train_labeled, valid_labeled, test_labeled, bkg_labeled):
        if len(arr):
            _check_forward_only(np.unique(arr[:, 1]))

    # Full vocabulary over every split + BKG (no dropping; full candidate set).
    entity_to_id, relation_to_id = _build_vocab(
        train_labeled, bkg_labeled, valid_labeled, test_labeled
    )

    # Training pool = train ∪ BKG.
    train_pool = train_labeled if len(bkg_labeled) == 0 else np.concatenate([train_labeled, bkg_labeled])
    train_pool_ids = _map_to_ids(train_pool, entity_to_id, relation_to_id)
    valid_ids = _map_to_ids(valid_labeled, entity_to_id, relation_to_id)
    test_ids = _map_to_ids(test_labeled, entity_to_id, relation_to_id)

    training = TriplesFactory(
        mapped_triples=_as_long_tensor(train_pool_ids),
        entity_to_id=entity_to_id,
        relation_to_id=relation_to_id,
        create_inverse_triples=create_inverse_triples,
    )
    validation = TriplesFactory(
        mapped_triples=_as_long_tensor(valid_ids),
        entity_to_id=entity_to_id,
        relation_to_id=relation_to_id,
        create_inverse_triples=create_inverse_triples,
    )

    queries, answers = _group_queries(test_ids)
    filters = _build_filters(train_pool_ids, valid_ids, test_ids)

    return BaselineData(
        training=training,
        validation=validation,
        queries=queries,
        answers=answers,
        filters=filters,
        num_entities=len(entity_to_id),
        vocab_stats=VocabStats(
            n_entities=len(entity_to_id),
            n_relations=len(relation_to_id),
            n_train_triples=len(train_labeled),
            n_bkg_triples=len(bkg_labeled),
            n_valid_triples=len(valid_labeled),
            n_test_triples=len(test_labeled),
        ),
    )
