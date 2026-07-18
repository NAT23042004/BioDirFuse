from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from loguru import logger

from biodirfuse.config.parser import load_config
from biodirfuse.dataloader.base import LoaderMode
from biodirfuse.evaluation.metrics import compute_performance, compute_ranks
from biodirfuse.training.seeding import set_global_seed
from biodirfuse.training.trainer import Trainer


@dataclass(frozen=True)
class SplitSanity:
    split: str
    queries_checked: int
    answers_checked: int
    zero_true_fraction: float
    mrr: float
    h1: float


@dataclass(frozen=True)
class SplitOverlap:
    comparison: str
    left_count: int
    right_count: int
    overlap_count: int
    examples: list[tuple[int, int, int]]


@dataclass(frozen=True)
class PairOverlap:
    comparison: str
    left_count: int
    right_count: int
    overlap_count: int
    examples: list[tuple[int, int]]


@dataclass(frozen=True)
class BackgroundFileAudit:
    file_name: str
    total_rows: int
    loaded_rows_after_cap: int
    reference_legacy_rows_after_cap: int


@dataclass(frozen=True)
class TrainingSanityReport:
    config_path: str
    dataset: str
    training_protocol: str
    evaluation_protocol: str
    number_of_entities: int
    number_of_forward_relations: int
    number_of_relation_ids: int
    relation_embedding_rows: int
    expected_relation_embedding_rows: int
    self_loop_relation_id: int
    self_loop_present: bool
    train_forward_triples: int
    background_triples: int
    training_graph_edges: int
    expected_training_graph_edges: int
    evaluation_graph_edges: int
    expected_evaluation_graph_edges: int
    used_relation_ids_by_split: dict[str, list[int]]
    background_files: list[BackgroundFileAudit]
    generated_relation_ids_in_raw_triples: dict[str, list[int]]
    query_relation_ids_by_split: dict[str, list[int]]
    split_overlaps: list[SplitOverlap]
    pair_overlaps: list[PairOverlap]
    split_sanity: list[SplitSanity]

    @property
    def split_leakage_ok(self) -> bool:
        return all(overlap.overlap_count == 0 for overlap in self.split_overlaps)

    @property
    def graph_shape_ok(self) -> bool:
        return (
            self.training_graph_edges == self.expected_training_graph_edges
            and self.evaluation_graph_edges == self.expected_evaluation_graph_edges
        )

    @property
    def training_protocol_ok(self) -> bool:
        train_relation_ids = self.used_relation_ids_by_split.get("train_data", [])
        if self.training_protocol == "forward":
            return all(relation_id < self.number_of_forward_relations for relation_id in train_relation_ids)
        if self.training_protocol == "bidirectional":
            return all(
                relation_id < 2 * self.number_of_forward_relations for relation_id in train_relation_ids
            ) and any(relation_id >= self.number_of_forward_relations for relation_id in train_relation_ids)
        return False

    @property
    def query_protocol_ok(self) -> bool:
        if self.evaluation_protocol == "forward":
            return all(
                relation_id < self.number_of_forward_relations
                for ids in self.query_relation_ids_by_split.values()
                for relation_id in ids
            )
        if self.evaluation_protocol == "bidirectional":
            return all(
                any(relation_id >= self.number_of_forward_relations for relation_id in ids)
                for ids in self.query_relation_ids_by_split.values()
                if ids
            )
        return False

    @property
    def passed(self) -> bool:
        if self.relation_embedding_rows != self.expected_relation_embedding_rows:
            return False
        if not self.self_loop_present:
            return False
        if not self.graph_shape_ok:
            return False
        if any(ids for ids in self.generated_relation_ids_in_raw_triples.values()):
            return False
        if not self.training_protocol_ok:
            return False
        if not self.query_protocol_ok:
            return False
        if not self.split_leakage_ok:
            return False
        return all(split.zero_true_fraction == 0.0 for split in self.split_sanity)


def _split_query_count(data_loader, mode: LoaderMode) -> int:
    if mode == LoaderMode.VALID:
        return len(data_loader.valid_queries)
    if mode == LoaderMode.TEST:
        return len(data_loader.test_queries)
    raise ValueError(f"Unsupported sanity split: {mode}")


def _used_relation_ids(data_loader) -> dict[str, list[int]]:
    used: dict[str, list[int]] = {}
    for attr in ("train_data", "valid_data", "test_data", "bkg_data"):
        data = getattr(data_loader, attr)
        used[attr] = sorted(set(data[:, 1].tolist())) if data is not None and len(data) else []
    return used


def _raw_relation_ids(data_loader) -> dict[str, list[int]]:
    raw_splits = {
        "train_triples": data_loader.train_triples,
        "valid_triples": data_loader.valid_triples,
        "test_triples": data_loader.test_triples,
        "BKG_triples": data_loader.BKG_triples,
    }
    return {
        split: sorted({int(triple[1]) for triple in triples}) if triples else []
        for split, triples in raw_splits.items()
    }


def _query_relation_ids(data_loader) -> dict[str, list[int]]:
    return {
        "valid": sorted(set(data_loader.valid_queries[:, 1].tolist())) if len(data_loader.valid_queries) else [],
        "test": sorted(set(data_loader.test_queries[:, 1].tolist())) if len(data_loader.test_queries) else [],
    }


def _background_file_audit(config) -> list[BackgroundFileAudit]:
    data_loader_config = config.data_loader
    if not data_loader_config.BKG_list:
        return []

    known_entities: set[str] = set()
    audits: list[BackgroundFileAudit] = []
    for file_name in data_loader_config.BKG_list:
        file_path = Path(data_loader_config.data_path) / file_name

        total_rows = 0
        reference_legacy_rows = 0
        with file_path.open(encoding="utf-8") as f:
            for line in f:
                triple = line.strip()
                if not triple:
                    continue
                if "\t" in triple:
                    head, _, tail = [part.strip() for part in triple.split("\t")]
                else:
                    head, _, tail = triple.split()

                total_rows += 1
                known_entities.add(head)
                if tail not in known_entities:
                    known_entities.add(tail)
                    reference_legacy_rows += 1

        if data_loader_config.max_BKG_triples != -1:
            loaded_rows = min(total_rows, data_loader_config.max_BKG_triples)
            reference_legacy_rows = min(reference_legacy_rows, data_loader_config.max_BKG_triples)
        else:
            loaded_rows = total_rows
        audits.append(
            BackgroundFileAudit(
                file_name=file_name,
                total_rows=total_rows,
                loaded_rows_after_cap=loaded_rows,
                reference_legacy_rows_after_cap=reference_legacy_rows,
            )
        )
    return audits


def _triple_set(data: np.ndarray | None) -> set[tuple[int, int, int]]:
    if data is None or len(data) == 0:
        return set()
    return {tuple(map(int, triple)) for triple in data.tolist()}


def _pair_set(data: np.ndarray | None) -> set[tuple[int, int]]:
    if data is None or len(data) == 0:
        return set()
    return {(int(head), int(tail)) for head, _, tail in data.tolist()}


def _split_overlaps(data_loader) -> list[SplitOverlap]:
    train_data = getattr(data_loader, "train_forward_data", data_loader.train_data)
    split_sets = {
        "train": _triple_set(train_data),
        "bkg": _triple_set(data_loader.bkg_data),
        "valid": _triple_set(data_loader.valid_data),
        "test": _triple_set(data_loader.test_data),
    }
    comparisons = [
        ("valid_vs_train", "valid", "train"),
        ("valid_vs_bkg", "valid", "bkg"),
        ("test_vs_train", "test", "train"),
        ("test_vs_bkg", "test", "bkg"),
        ("valid_vs_test", "valid", "test"),
    ]

    overlaps: list[SplitOverlap] = []
    for comparison, left_name, right_name in comparisons:
        left = split_sets[left_name]
        right = split_sets[right_name]
        overlap = sorted(left & right)
        overlaps.append(
            SplitOverlap(
                comparison=comparison,
                left_count=len(left),
                right_count=len(right),
                overlap_count=len(overlap),
                examples=overlap[:5],
            )
        )
    return overlaps


def _pair_overlaps(data_loader) -> list[PairOverlap]:
    train_data = getattr(data_loader, "train_forward_data", data_loader.train_data)
    split_sets = {
        "train": _pair_set(train_data),
        "bkg": _pair_set(data_loader.bkg_data),
        "valid": _pair_set(data_loader.valid_data),
        "test": _pair_set(data_loader.test_data),
    }
    comparisons = [
        ("valid_vs_train", "valid", "train"),
        ("valid_vs_bkg", "valid", "bkg"),
        ("test_vs_train", "test", "train"),
        ("test_vs_bkg", "test", "bkg"),
        ("valid_vs_test", "valid", "test"),
    ]

    overlaps: list[PairOverlap] = []
    for comparison, left_name, right_name in comparisons:
        left = split_sets[left_name]
        right = split_sets[right_name]
        overlap = sorted(left & right)
        overlaps.append(
            PairOverlap(
                comparison=comparison,
                left_count=len(left),
                right_count=len(right),
                overlap_count=len(overlap),
                examples=overlap[:5],
            )
        )
    return overlaps


def _probe_split(trainer: Trainer, mode: LoaderMode, max_queries: int) -> SplitSanity:
    data_loader = trainer.data_loader
    number_of_queries = _split_query_count(data_loader, mode)
    limit = min(max_queries, number_of_queries)
    if limit == 0:
        return SplitSanity(mode.value, 0, 0, 0.0, 0.0, 0.0)

    ranks: list[float] = []
    answers_per_query: list[int] = []
    zero_true_scores = 0
    true_scores_total = 0

    selected_indices = (
        np.arange(number_of_queries, dtype=np.int64)
        if limit == number_of_queries
        else np.linspace(0, number_of_queries - 1, limit, dtype=np.int64)
    )
    batch_size = min(trainer.eval_batch_size, limit)
    trainer.model.eval()
    with torch.no_grad():
        for start in range(0, limit, batch_size):
            batch_index = selected_indices[start : start + batch_size]
            subjects, relations, objects, answer_counts = data_loader.get_batch(batch_index, mode=mode)
            answers_per_query.extend(answer_counts)

            scores, _ = trainer.model(
                torch.from_numpy(subjects).to(trainer.device),
                torch.from_numpy(relations).to(trainer.device),
                mode=mode,
            )
            scores_np = scores.detach().cpu().numpy()

            true_scores = scores_np[objects.astype(bool)]
            zero_true_scores += int(np.sum(true_scores == 0.0))
            true_scores_total += int(true_scores.size)

            filters = trainer._build_filters(subjects, relations, objects.shape[1])
            ranks.extend(compute_ranks(scores_np, objects, filters))

    metrics = compute_performance(np.array(ranks), answers_per_query)
    zero_fraction = zero_true_scores / true_scores_total if true_scores_total else 0.0
    return SplitSanity(
        split=mode.value,
        queries_checked=limit,
        answers_checked=true_scores_total,
        zero_true_fraction=float(zero_fraction),
        mrr=metrics["mrr"],
        h1=metrics["h1"],
    )


def run_training_sanity(
    config_path: str, max_queries: int = 128, save_dir: str = "/tmp/biodirfuse_training_sanity"
) -> TrainingSanityReport:
    config = load_config(config_path)
    config.trainer.save_dir = save_dir
    config.trainer.use_amp = False
    if config.trainer.device == "cuda" and not torch.cuda.is_available():
        config.trainer.device = "cpu"

    set_global_seed(config.trainer.seed)

    trainer = Trainer(config.data_loader, config.model, config.trainer)
    trainer.model = trainer.model.to(config.trainer.device)
    data_loader = trainer.data_loader

    used_relation_ids = _used_relation_ids(data_loader)
    raw_relation_ids = _raw_relation_ids(data_loader)
    generated_relation_ids = {
        split: [relation_id for relation_id in ids if relation_id >= data_loader.number_of_relations]
        for split, ids in raw_relation_ids.items()
    }
    kg_relation_ids = set(data_loader.KG[:, 1].tolist())
    self_loop_relation_id = 2 * data_loader.number_of_relations
    background_triples = len(data_loader.bkg_data)
    train_forward_triples = len(data_loader.train_forward_data)

    return TrainingSanityReport(
        config_path=config_path,
        dataset=config.data_loader.dataset,
        training_protocol=config.data_loader.training_protocol,
        evaluation_protocol=config.data_loader.evaluation_protocol,
        number_of_entities=data_loader.number_of_entities,
        number_of_forward_relations=data_loader.number_of_relations,
        number_of_relation_ids=data_loader.number_of_relation_ids,
        relation_embedding_rows=trainer.model.cp_embed.relation_embeddings.weight.shape[0],
        expected_relation_embedding_rows=2 * data_loader.number_of_relations + 1,
        self_loop_relation_id=self_loop_relation_id,
        self_loop_present=self_loop_relation_id in kg_relation_ids,
        train_forward_triples=train_forward_triples,
        background_triples=background_triples,
        training_graph_edges=len(data_loader.KG),
        expected_training_graph_edges=2 * background_triples + data_loader.number_of_entities,
        evaluation_graph_edges=len(data_loader.test_KG),
        expected_evaluation_graph_edges=2 * len(data_loader.combined_data) + data_loader.number_of_entities,
        used_relation_ids_by_split=used_relation_ids,
        background_files=_background_file_audit(config),
        generated_relation_ids_in_raw_triples=generated_relation_ids,
        query_relation_ids_by_split=_query_relation_ids(data_loader),
        split_overlaps=_split_overlaps(data_loader),
        pair_overlaps=_pair_overlaps(data_loader),
        split_sanity=[
            _probe_split(trainer, LoaderMode.VALID, max_queries),
            _probe_split(trainer, LoaderMode.TEST, max_queries),
        ],
    )


def _print_report(report: TrainingSanityReport) -> None:
    status = "PASS" if report.passed else "FAIL"
    print(f"[{status}] {report.dataset}: {report.config_path}")
    print(f"  training_protocol={report.training_protocol} ok={report.training_protocol_ok}")
    print(f"  evaluation_protocol={report.evaluation_protocol}")
    print(
        f"  entities={report.number_of_entities} forward_relations={report.number_of_forward_relations} "
        f"relation_ids={report.number_of_relation_ids}"
    )
    print(
        f"  relation_embedding_rows={report.relation_embedding_rows} expected={report.expected_relation_embedding_rows}"
    )
    print(f"  self_loop_id={report.self_loop_relation_id} present={report.self_loop_present}")
    print(
        f"  graph_edges=train {report.training_graph_edges}/{report.expected_training_graph_edges} "
        f"eval {report.evaluation_graph_edges}/{report.expected_evaluation_graph_edges} "
        f"ok={report.graph_shape_ok}"
    )
    print(f"  split_counts=background {report.background_triples} train_forward {report.train_forward_triples}")
    print(f"  used_relation_ids={report.used_relation_ids_by_split}")
    if report.background_files:
        print(
            "  background_files="
            f"{ {audit.file_name: {'rows': audit.total_rows, 'loaded_after_cap': audit.loaded_rows_after_cap, 'reference_legacy_after_cap': audit.reference_legacy_rows_after_cap} for audit in report.background_files} }"
        )
    print(f"  generated_ids_in_raw_triples={report.generated_relation_ids_in_raw_triples}")
    print(f"  query_relation_ids={report.query_relation_ids_by_split} protocol_ok={report.query_protocol_ok}")
    print(
        "  split_overlaps="
        f"{ {overlap.comparison: overlap.overlap_count for overlap in report.split_overlaps} } "
        f"leakage_ok={report.split_leakage_ok}"
    )
    print(
        "  pair_overlaps="
        f"{ {overlap.comparison: overlap.overlap_count for overlap in report.pair_overlaps} } "
        "advisory=True"
    )
    for split in report.split_sanity:
        print(
            f"  {split.split}: queries={split.queries_checked} answers={split.answers_checked} "
            f"zero_true_fraction={split.zero_true_fraction:.6f} "
            f"random_init_mrr={split.mrr:.6f} h1={split.h1:.6f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run pre-training sanity checks for trustworthy KG completion results."
    )
    parser.add_argument("--config", action="append", required=True, help="Path to a pipeline YAML config. Repeatable.")
    parser.add_argument("--max-queries", type=int, default=128, help="Max validation/test queries to probe per config.")
    parser.add_argument("--save-dir", default="/tmp/biodirfuse_training_sanity", help="Temporary Trainer save directory.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    parser.add_argument("--verbose", action="store_true", help="Keep loader/trainer logs enabled.")
    args = parser.parse_args()

    if not args.verbose:
        logger.remove()

    reports = [run_training_sanity(path, max_queries=args.max_queries, save_dir=args.save_dir) for path in args.config]
    if args.json:
        print(json.dumps([asdict(report) | {"passed": report.passed} for report in reports], indent=2))
    else:
        for report in reports:
            _print_report(report)

    return 0 if all(report.passed for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
