from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

METRICS = ("mrr", "h1", "h3", "h10", "h50", "map_1", "map_3", "map_10", "map_50")
PAPER_METRICS = ("mrr", "h1", "h3", "h10", "h50")
REQUIRED_DATA_FINGERPRINT_FILES = {"entities", "relations", "train", "valid", "test"}
DEFAULT_MAX_PAPER_MRR = 0.95
DEFAULT_MAX_PAPER_H1 = 0.95


@dataclass(frozen=True)
class ComparableRunKey:
    dataset: str
    data_path: str
    max_bkg_triples: int
    fact_ratio: float
    enable_remove_1hop_edges: bool
    training_protocol: str
    evaluation_protocol: str
    bkg_list: tuple[str, ...]
    hidden_dimension: int
    attention_dimension: int
    relation_embedding_dimension: int
    number_of_layers: int
    number_of_nodes_topk: int
    number_of_edges_topk: int
    tau: float
    dropout: float
    activation_function: str
    gate: str
    lambda_score: float
    use_n3_regularization: bool
    regularization_weight: float
    initial_size: float
    learning_rate: float
    decay_rate: float
    weight_decay: float
    batch_size: int
    eval_batch_size: int
    optimizer: str
    scheduler: str
    use_amp: bool
    num_epochs: int
    eval_interval: int
    max_train_batches: int | None
    train_batch_sampling: str
    max_eval_queries: int | None
    eval_query_sampling: str
    source_fingerprint: tuple[str | None, str | None, str | None]
    data_fingerprints: tuple[tuple[str, bool, str | None, int | None, int | None], ...]


@dataclass(frozen=True)
class RunRecord:
    summary_path: str
    config_path: str
    method: str
    dataset: str
    training_protocol: str
    evaluation_protocol: str
    use_gated_fusion: bool
    refinement_cell: str
    use_dqap: bool
    seed: int
    best_epoch: int
    best_valid: dict[str, float]
    best_test: dict[str, float]
    source_state: dict[str, Any] | None
    data_fingerprints: dict[str, Any] | None
    comparable_key: ComparableRunKey
    bounded_run: bool


@dataclass(frozen=True)
class RunAggregate:
    config_path: str
    method: str
    dataset: str
    training_protocol: str
    evaluation_protocol: str
    use_gated_fusion: bool
    refinement_cell: str
    use_dqap: bool
    seeds: list[int]
    n: int
    best_epoch_mean: float
    best_epoch_std: float
    metrics: dict[str, float]


def discover_summary_paths(paths: list[str]) -> list[Path]:
    summary_paths: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            summary_paths.extend(path.rglob("run_summary.json"))
        elif path.name == "run_summary.json":
            summary_paths.append(path)
        else:
            raise ValueError(f"Expected a run_summary.json file or directory, got: {path}")
    return sorted(set(summary_paths))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolved_config_path(summary_path: Path, summary: dict[str, Any]) -> Path:
    configured = summary.get("resolved_config_path")
    if configured:
        path = Path(configured)
        if path.exists():
            return path
    fallback = summary_path.parent / "resolved_config.json"
    if fallback.exists():
        return fallback
    raise ValueError(f"Missing resolved config for summary: {summary_path}")


def _metric_dict(raw_metrics: dict[str, Any], summary_path: Path, split: str) -> dict[str, float]:
    if raw_metrics is None:
        raise ValueError(f"{summary_path} has no best_{split} metrics; run at least one evaluation interval")
    missing = [metric for metric in METRICS if metric not in raw_metrics]
    if missing:
        raise ValueError(f"{summary_path} best_{split} metrics missing: {missing}")
    return {metric: float(raw_metrics[metric]) for metric in METRICS}


def _runtime_limits(summary: dict[str, Any]) -> dict[str, int | str | None]:
    raw_limits = summary.get("runtime_limits") or {}
    return {
        "max_train_batches": raw_limits.get("max_train_batches"),
        "train_batch_sampling": raw_limits.get("train_batch_sampling", "full"),
        "max_eval_queries": raw_limits.get("max_eval_queries"),
        "eval_query_sampling": raw_limits.get("eval_query_sampling", "full"),
    }


def _is_bounded_summary(summary: dict[str, Any]) -> bool:
    limits = _runtime_limits(summary)
    return limits["max_train_batches"] is not None or limits["max_eval_queries"] is not None


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _data_fingerprint_key(
    data_fingerprints: dict[str, Any] | None,
) -> tuple[tuple[str, bool, str | None, int | None, int | None], ...]:
    if not data_fingerprints:
        return ()

    files = data_fingerprints.get("files") or {}
    return tuple(
        (
            str(name),
            bool(metadata.get("exists")),
            metadata.get("sha256"),
            _optional_int(metadata.get("size_bytes")),
            _optional_int(metadata.get("rows")),
        )
        for name, metadata in sorted(files.items())
    )


def _source_fingerprint_key(source_state: dict[str, Any] | None) -> tuple[str | None, str | None, str | None]:
    if not source_state:
        return None, None, None
    return (
        source_state.get("git_commit"),
        source_state.get("git_diff_sha256"),
        source_state.get("git_untracked_sha256"),
    )


def _comparable_key(
    resolved_config: dict[str, Any],
    runtime_limits: dict[str, int | str | None],
    source_state: dict[str, Any] | None,
    data_fingerprints: dict[str, Any] | None,
) -> ComparableRunKey:
    data_loader = resolved_config["data_loader"]
    model = resolved_config["model"]
    trainer = resolved_config["trainer"]
    return ComparableRunKey(
        dataset=data_loader["dataset"],
        data_path=data_loader["data_path"],
        max_bkg_triples=int(data_loader["max_BKG_triples"]),
        fact_ratio=float(data_loader["fact_ratio"]),
        enable_remove_1hop_edges=bool(data_loader["enable_remove_1hop_edges"]),
        training_protocol=data_loader["training_protocol"],
        evaluation_protocol=data_loader["evaluation_protocol"],
        bkg_list=tuple(data_loader.get("BKG_list") or ()),
        hidden_dimension=int(model["hidden_dimension"]),
        attention_dimension=int(model["attention_dimension"]),
        relation_embedding_dimension=int(model["relation_embedding_dimension"]),
        number_of_layers=int(model["number_of_layers"]),
        number_of_nodes_topk=int(model["number_of_nodes_topk"]),
        number_of_edges_topk=int(model["number_of_edges_topk"]),
        tau=float(model["tau"]),
        dropout=float(model["dropout"]),
        activation_function=model["activation_function"],
        gate=model["gate"],
        lambda_score=float(model["Lambda"]),
        use_n3_regularization=bool(model["use_n3_regularization"]),
        regularization_weight=float(model["regularization_weight"]),
        initial_size=float(model["initial_size"]),
        learning_rate=float(trainer["learning_rate"]),
        decay_rate=float(trainer["decay_rate"]),
        weight_decay=float(trainer["weight_decay"]),
        batch_size=int(trainer["batch_size"]),
        eval_batch_size=int(trainer["eval_batch_size"]),
        optimizer=trainer["optimizer"],
        scheduler=trainer["scheduler"],
        use_amp=bool(trainer["use_amp"]),
        num_epochs=int(trainer["num_epochs"]),
        eval_interval=int(trainer["eval_interval"]),
        max_train_batches=runtime_limits["max_train_batches"],
        train_batch_sampling=str(runtime_limits["train_batch_sampling"]),
        max_eval_queries=runtime_limits["max_eval_queries"],
        eval_query_sampling=str(runtime_limits["eval_query_sampling"]),
        source_fingerprint=_source_fingerprint_key(source_state),
        data_fingerprints=_data_fingerprint_key(data_fingerprints),
    )


def load_run_record(summary_path: Path, allow_bounded: bool = False) -> RunRecord:
    summary = _read_json(summary_path)
    bounded_run = _is_bounded_summary(summary)
    if bounded_run and not allow_bounded:
        raise ValueError(
            f"{summary_path} is a bounded pilot run. Re-run without max_train/max_eval limits for paper aggregation, "
            "or pass --allow-bounded only for diagnostic summaries."
        )

    resolved_config = _read_json(_resolved_config_path(summary_path, summary))
    data_loader = resolved_config["data_loader"]
    model = resolved_config["model"]
    trainer = resolved_config["trainer"]
    config_path = summary.get("config_path") or "<unknown>"
    best_epoch = summary.get("best_epoch")
    if best_epoch is None:
        raise ValueError(f"{summary_path} has no validation-selected best epoch")

    return RunRecord(
        summary_path=str(summary_path),
        config_path=config_path,
        method=Path(config_path).stem,
        dataset=data_loader["dataset"],
        training_protocol=data_loader["training_protocol"],
        evaluation_protocol=data_loader["evaluation_protocol"],
        use_gated_fusion=bool(model["use_gated_fusion"]),
        refinement_cell=model["refinement_cell"],
        use_dqap=bool(model["use_dqap"]),
        seed=int(trainer["seed"]),
        best_epoch=int(best_epoch),
        best_valid=_metric_dict(summary.get("best_valid"), summary_path, "valid"),
        best_test=_metric_dict(summary.get("best_test"), summary_path, "test"),
        source_state=summary.get("source_state"),
        data_fingerprints=summary.get("data_fingerprints"),
        comparable_key=_comparable_key(
            resolved_config,
            _runtime_limits(summary),
            summary.get("source_state"),
            summary.get("data_fingerprints"),
        ),
        bounded_run=bounded_run,
    )


def load_run_records(paths: list[str], allow_bounded: bool = False) -> list[RunRecord]:
    summary_paths = discover_summary_paths(paths)
    if not summary_paths:
        raise ValueError(f"No run_summary.json files found under: {paths}")
    return [load_run_record(path, allow_bounded=allow_bounded) for path in summary_paths]


def assert_comparable_records(records: list[RunRecord]) -> None:
    if len(records) <= 1:
        return
    reference = records[0]
    mismatches = [record for record in records[1:] if record.comparable_key != reference.comparable_key]
    if not mismatches:
        return
    lines = [f"reference {reference.summary_path}: {reference.comparable_key}"]
    lines.extend(f"mismatch {record.summary_path}: {record.comparable_key}" for record in mismatches)
    raise ValueError("Run summaries are not comparable. " + "; ".join(lines))


def assert_required_provenance_records(records: list[RunRecord]) -> None:
    messages: list[str] = []

    for record in records:
        source_state = record.source_state or {}
        if not source_state.get("git_available") or not source_state.get("git_commit"):
            messages.append(f"{record.summary_path} missing git source provenance")
        if "git_diff_sha256" not in source_state or "git_untracked_sha256" not in source_state:
            messages.append(f"{record.summary_path} missing git source fingerprint")

        data_fingerprints = record.data_fingerprints or {}
        files = data_fingerprints.get("files") or {}
        required_files = _required_data_fingerprint_files(record)
        missing_files = sorted(required_files - set(files))
        if missing_files:
            messages.append(f"{record.summary_path} missing data fingerprints: {missing_files}")

        incomplete_files = []
        for name, metadata in sorted(files.items()):
            if _is_allowed_missing_entities_file(record, name, metadata, files):
                continue
            if not metadata.get("exists") or not metadata.get("sha256"):
                incomplete_files.append(name)
        if incomplete_files:
            messages.append(f"{record.summary_path} has incomplete data fingerprints: {incomplete_files}")

    if messages:
        raise ValueError("Run summaries are missing required provenance. " + "; ".join(messages))


def _required_data_fingerprint_files(record: RunRecord) -> set[str]:
    required = set(REQUIRED_DATA_FINGERPRINT_FILES)
    required.update(f"bkg:{path}" for path in record.comparable_key.bkg_list)
    return required


def _has_complete_fingerprints(files: dict[str, Any], names: set[str]) -> bool:
    for name in names:
        metadata = files.get(name)
        if not metadata or not metadata.get("exists") or not metadata.get("sha256"):
            return False
    return True


def _is_allowed_missing_entities_file(
    record: RunRecord,
    name: str,
    metadata: dict[str, Any],
    files: dict[str, Any],
) -> bool:
    if name != "entities" or record.dataset != "disgenet":
        return False
    if metadata.get("exists") or metadata.get("sha256"):
        return False

    # DisGeNet intentionally infers entities from the split and background triples.
    # Accept a missing entities.txt only when every file that can define an entity
    # has a complete fingerprint, so the inferred entity universe is auditable.
    entity_source_files = {"train", "valid", "test"}
    entity_source_files.update(f"bkg:{path}" for path in record.comparable_key.bkg_list)
    return _has_complete_fingerprints(files, entity_source_files)


def assert_unique_config_seed_records(records: list[RunRecord]) -> None:
    grouped: dict[tuple[str, int], list[RunRecord]] = {}
    for record in records:
        grouped.setdefault((record.config_path, record.seed), []).append(record)

    duplicates = {key: group for key, group in grouped.items() if len(group) > 1}
    if not duplicates:
        return

    lines = []
    for (config_path, seed), group in sorted(duplicates.items()):
        paths = ", ".join(record.summary_path for record in group)
        lines.append(f"{config_path} seed={seed}: {paths}")
    raise ValueError("Duplicate run summaries for the same config/seed. " + "; ".join(lines))


def assert_expected_coverage(
    records: list[RunRecord],
    expected_configs: list[str] | None = None,
    expected_seeds: list[int] | None = None,
) -> None:
    expected_config_set = set(expected_configs or [])
    expected_seed_set = set(expected_seeds or [])
    actual_configs = {record.config_path for record in records}
    actual_by_config: dict[str, set[int]] = {}
    for record in records:
        actual_by_config.setdefault(record.config_path, set()).add(record.seed)

    messages: list[str] = []
    if expected_config_set:
        missing_configs = sorted(expected_config_set - actual_configs)
        unexpected_configs = sorted(actual_configs - expected_config_set)
        if missing_configs:
            messages.append(f"missing configs: {missing_configs}")
        if unexpected_configs:
            messages.append(f"unexpected configs: {unexpected_configs}")

    if expected_seed_set:
        configs_to_check = sorted(expected_config_set or actual_configs)
        for config_path in configs_to_check:
            actual_seed_set = actual_by_config.get(config_path, set())
            missing_seeds = sorted(expected_seed_set - actual_seed_set)
            unexpected_seeds = sorted(actual_seed_set - expected_seed_set)
            if missing_seeds:
                messages.append(f"{config_path} missing seeds: {missing_seeds}")
            if unexpected_seeds:
                messages.append(f"{config_path} unexpected seeds: {unexpected_seeds}")

    if messages:
        raise ValueError("Run summary coverage mismatch. " + "; ".join(messages))


def _validate_metric_threshold(value: float, name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")


def assert_metric_plausibility_records(
    records: list[RunRecord],
    max_mrr: float = DEFAULT_MAX_PAPER_MRR,
    max_h1: float = DEFAULT_MAX_PAPER_H1,
) -> None:
    _validate_metric_threshold(max_mrr, "--max-paper-mrr")
    _validate_metric_threshold(max_h1, "--max-paper-h1")

    messages: list[str] = []
    for record in records:
        for split, metrics in (("valid", record.best_valid), ("test", record.best_test)):
            if metrics["mrr"] > max_mrr:
                messages.append(f"{record.summary_path} {split}_mrr={metrics['mrr']:.6f} exceeds {max_mrr:.6f}")
            if metrics["h1"] > max_h1:
                messages.append(f"{record.summary_path} {split}_h1={metrics['h1']:.6f} exceeds {max_h1:.6f}")

    if messages:
        raise ValueError(
            "Suspiciously high validation/test metrics detected. "
            "Review leakage, score defaults, filters, and protocol before using these results in a paper. "
            + "; ".join(messages)
        )


def _mean_std(values: list[float]) -> tuple[float, float]:
    array = np.array(values, dtype=np.float64)
    std = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    return float(np.mean(array)), std


def aggregate_records(records: list[RunRecord]) -> list[RunAggregate]:
    grouped: dict[str, list[RunRecord]] = {}
    for record in records:
        grouped.setdefault(record.config_path, []).append(record)

    aggregates: list[RunAggregate] = []
    for config_path, group in sorted(grouped.items()):
        first = group[0]
        metrics: dict[str, float] = {}
        for split in ("valid", "test"):
            for metric in METRICS:
                values = [getattr(record, f"best_{split}")[metric] for record in group]
                mean, std = _mean_std(values)
                metrics[f"{split}_{metric}_mean"] = mean
                metrics[f"{split}_{metric}_std"] = std
        best_epoch_mean, best_epoch_std = _mean_std([float(record.best_epoch) for record in group])
        aggregates.append(
            RunAggregate(
                config_path=config_path,
                method=first.method,
                dataset=first.dataset,
                training_protocol=first.training_protocol,
                evaluation_protocol=first.evaluation_protocol,
                use_gated_fusion=first.use_gated_fusion,
                refinement_cell=first.refinement_cell,
                use_dqap=first.use_dqap,
                seeds=sorted(record.seed for record in group),
                n=len(group),
                best_epoch_mean=best_epoch_mean,
                best_epoch_std=best_epoch_std,
                metrics=metrics,
            )
        )
    return aggregates


def _print_aggregate(aggregate: RunAggregate) -> None:
    seeds = ",".join(str(seed) for seed in aggregate.seeds)
    print(
        f"summary config={aggregate.config_path} method={aggregate.method} dataset={aggregate.dataset} "
        f"train_protocol={aggregate.training_protocol} eval_protocol={aggregate.evaluation_protocol} "
        f"use_gated_fusion={aggregate.use_gated_fusion} refinement_cell={aggregate.refinement_cell} "
        f"use_dqap={aggregate.use_dqap} "
        f"seeds={seeds} n={aggregate.n} "
        f"best_epoch={aggregate.best_epoch_mean:.2f}+/-{aggregate.best_epoch_std:.2f} "
        f"valid_mrr={aggregate.metrics['valid_mrr_mean']:.6f}+/-{aggregate.metrics['valid_mrr_std']:.6f} "
        f"test_mrr={aggregate.metrics['test_mrr_mean']:.6f}+/-{aggregate.metrics['test_mrr_std']:.6f} "
        f"test_h1={aggregate.metrics['test_h1_mean']:.6f}+/-{aggregate.metrics['test_h1_std']:.6f} "
        f"test_h10={aggregate.metrics['test_h10_mean']:.6f}+/-{aggregate.metrics['test_h10_std']:.6f}"
    )


def _write_csv(path: str, aggregates: list[RunAggregate], include_reference_map: bool = False) -> None:
    csv_metrics = METRICS if include_reference_map else PAPER_METRICS
    fieldnames = [
        "config_path",
        "method",
        "dataset",
        "training_protocol",
        "evaluation_protocol",
        "use_gated_fusion",
        "refinement_cell",
        "use_dqap",
        "seeds",
        "n",
        "best_epoch_mean",
        "best_epoch_std",
    ]
    fieldnames.extend(
        f"{split}_{metric}_{stat}"
        for split in ("valid", "test")
        for metric in csv_metrics
        for stat in ("mean", "std")
    )
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for aggregate in aggregates:
            row = {
                "config_path": aggregate.config_path,
                "method": aggregate.method,
                "dataset": aggregate.dataset,
                "training_protocol": aggregate.training_protocol,
                "evaluation_protocol": aggregate.evaluation_protocol,
                "use_gated_fusion": aggregate.use_gated_fusion,
                "refinement_cell": aggregate.refinement_cell,
                "use_dqap": aggregate.use_dqap,
                "seeds": ",".join(str(seed) for seed in aggregate.seeds),
                "n": aggregate.n,
                "best_epoch_mean": aggregate.best_epoch_mean,
                "best_epoch_std": aggregate.best_epoch_std,
            }
            row.update(
                {
                    f"{split}_{metric}_{stat}": aggregate.metrics[f"{split}_{metric}_{stat}"]
                    for split in ("valid", "test")
                    for metric in csv_metrics
                    for stat in ("mean", "std")
                }
            )
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize validation-selected run_summary.json metrics.")
    parser.add_argument("paths", nargs="+", help="run_summary.json files or directories containing them.")
    parser.add_argument(
        "--require-comparable",
        action="store_true",
        help="Fail if summaries differ in dataset files, split, protocol, background, or epoch budget settings.",
    )
    parser.add_argument(
        "--allow-bounded",
        action="store_true",
        help="Allow bounded pilot run summaries. Do not use this for paper tables.",
    )
    parser.add_argument("--expect-config", action="append", help="Expected config path. Repeatable.")
    parser.add_argument("--expect-seed", action="append", type=int, help="Expected seed. Repeatable.")
    parser.add_argument(
        "--max-paper-mrr",
        type=float,
        default=DEFAULT_MAX_PAPER_MRR,
        help="Maximum allowed validation/test MRR for paper aggregation sanity checks.",
    )
    parser.add_argument(
        "--max-paper-h1",
        type=float,
        default=DEFAULT_MAX_PAPER_H1,
        help="Maximum allowed validation/test Hits@1 for paper aggregation sanity checks.",
    )
    parser.add_argument(
        "--disable-metric-plausibility",
        action="store_true",
        help="Disable near-perfect metric guard. Use only after manual leakage/protocol review.",
    )
    parser.add_argument("--json", action="store_true", help="Emit records and aggregates as JSON.")
    parser.add_argument("--csv", help="Write aggregate metrics to a CSV file.")
    parser.add_argument(
        "--include-reference-map",
        action="store_true",
        help=(
            "Include MAP columns that reproduce the reference implementation's nonstandard formula. "
            "Paper CSV output excludes them by default."
        ),
    )
    args = parser.parse_args()

    records = load_run_records(args.paths, allow_bounded=args.allow_bounded)
    assert_unique_config_seed_records(records)
    assert_expected_coverage(records, expected_configs=args.expect_config, expected_seeds=args.expect_seed)
    if args.require_comparable:
        assert_required_provenance_records(records)
        assert_comparable_records(records)
        if not args.disable_metric_plausibility:
            assert_metric_plausibility_records(records, max_mrr=args.max_paper_mrr, max_h1=args.max_paper_h1)
    aggregates = aggregate_records(records)

    if args.csv:
        _write_csv(args.csv, aggregates, include_reference_map=args.include_reference_map)

    if args.json:
        print(
            json.dumps(
                {
                    "records": [asdict(record) for record in records],
                    "aggregates": [asdict(aggregate) for aggregate in aggregates],
                },
                indent=2,
            )
        )
    else:
        for aggregate in aggregates:
            _print_aggregate(aggregate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
