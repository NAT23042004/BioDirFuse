import hashlib
import json

import numpy as np
import pytest
from scripts.training.provenance import dataset_fingerprints, file_fingerprint
from scripts.training.summarize_runs import (
    METRICS,
    aggregate_records,
    assert_comparable_records,
    assert_expected_coverage,
    assert_metric_plausibility_records,
    assert_required_provenance_records,
    assert_unique_config_seed_records,
    load_run_records,
)


def _metrics(mrr: float) -> dict[str, float]:
    return {metric: mrr if metric == "mrr" else 0.0 for metric in METRICS}


def _data_fingerprints(train_hash: str = "a", entities_exists: bool = True) -> dict:
    return {
        "files": {
            "entities": {
                "exists": entities_exists,
                "sha256": "e" * 64 if entities_exists else None,
                "size_bytes": 10 if entities_exists else None,
                "rows": 1 if entities_exists else None,
            },
            "relations": {
                "exists": True,
                "sha256": "r" * 64,
                "size_bytes": 10,
                "rows": 1,
            },
            "train": {
                "exists": True,
                "sha256": train_hash * 64,
                "size_bytes": 10,
                "rows": 1,
            },
            "valid": {
                "exists": True,
                "sha256": "v" * 64,
                "size_bytes": 10,
                "rows": 1,
            },
            "test": {
                "exists": True,
                "sha256": "t" * 64,
                "size_bytes": 10,
                "rows": 1,
            },
            "bkg:background_knowledge/disease-drug.txt": {
                "exists": True,
                "sha256": "d" * 64,
                "size_bytes": 10,
                "rows": 1,
            },
            "bkg:background_knowledge/chemical-gene.txt": {
                "exists": True,
                "sha256": "c" * 64,
                "size_bytes": 10,
                "rows": 1,
            },
        }
    }


def _write_run_summary(
    root,
    *,
    config_path: str,
    seed: int,
    valid_mrr: float,
    test_mrr: float,
    evaluation_protocol: str = "bidirectional",
    number_of_layers: int = 6,
    use_gated_fusion: bool = False,
    refinement_cell: str = "LSTMCell",
    use_dqap: bool = False,
    runtime_limits: dict | None = None,
    data_fingerprints: dict | None = None,
    source_state: dict | None = None,
):
    run_dir = root / f"seed_{seed}_{evaluation_protocol}_{number_of_layers}_{len(list(root.iterdir()))}"
    run_dir.mkdir(parents=True)
    resolved_config = {
        "data_loader": {
            "dataset": "disgenet",
            "data_path": "data/Disease-Gene",
            "max_BKG_triples": 15000,
            "fact_ratio": 0.92,
            "enable_remove_1hop_edges": False,
            "training_protocol": "bidirectional",
            "evaluation_protocol": evaluation_protocol,
            "BKG_list": [
                "background_knowledge/disease-drug.txt",
                "background_knowledge/chemical-gene.txt",
            ],
        },
        "model": {
            "hidden_dimension": 32,
            "attention_dimension": 5,
            "relation_embedding_dimension": 32,
            "number_of_layers": number_of_layers,
            "number_of_nodes_topk": 800,
            "number_of_edges_topk": -1,
            "tau": 1.0,
            "dropout": 0.05,
            "activation_function": "tanh",
            "gate": "GRU",
            "Lambda": 0.7,
            "use_gated_fusion": use_gated_fusion,
            "refinement_cell": refinement_cell,
            "use_dqap": use_dqap,
            "use_n3_regularization": True,
            "regularization_weight": 0.1,
            "initial_size": 0.001,
        },
        "trainer": {
            "seed": seed,
            "learning_rate": 0.003,
            "decay_rate": 0.994,
            "weight_decay": 0.000017,
            "batch_size": 12,
            "eval_batch_size": 12,
            "optimizer": "Adam",
            "scheduler": "exp",
            "use_amp": False,
            "num_epochs": 100,
            "eval_interval": 1,
        },
    }
    resolved_path = run_dir / "resolved_config.json"
    resolved_path.write_text(json.dumps(resolved_config), encoding="utf-8")
    summary = {
        "config_path": config_path,
        "resolved_config_path": str(resolved_path),
        "best_epoch": 7,
        "best_valid": _metrics(valid_mrr),
        "best_test": _metrics(test_mrr),
    }
    if runtime_limits is not None:
        summary["runtime_limits"] = runtime_limits
        summary["bounded_run"] = (
            runtime_limits.get("max_train_batches") is not None or runtime_limits.get("max_eval_queries") is not None
        )
    if data_fingerprints is not None:
        summary["data_fingerprints"] = data_fingerprints
    if source_state is not None:
        summary["source_state"] = source_state
    summary_path = run_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    return summary_path


def test_file_fingerprint_records_size_rows_and_sha256(tmp_path):
    path = tmp_path / "train.txt"
    content = "a\tr\tb\nc\tr\td\n"
    path.write_text(content, encoding="utf-8")

    fingerprint = file_fingerprint(path)

    assert fingerprint["exists"] is True
    assert fingerprint["size_bytes"] == len(content.encode("utf-8"))
    assert fingerprint["rows"] == 2
    assert fingerprint["sha256"] == hashlib.sha256(content.encode("utf-8")).hexdigest()


def test_dataset_fingerprints_include_core_and_background_files(tmp_path):
    data_path = tmp_path / "data"
    bkg_path = data_path / "background_knowledge"
    bkg_path.mkdir(parents=True)
    for file_name in ("entities.txt", "relations.txt", "train.txt", "valid.txt", "test.txt"):
        (data_path / file_name).write_text("one\n", encoding="utf-8")
    (bkg_path / "chemical-gene.txt").write_text("a\tr\tb\n", encoding="utf-8")

    fingerprints = dataset_fingerprints(
        {
            "data_path": str(data_path),
            "BKG_list": ["background_knowledge/chemical-gene.txt"],
        }
    )

    assert set(fingerprints["files"]) == {
        "entities",
        "relations",
        "train",
        "valid",
        "test",
        "bkg:background_knowledge/chemical-gene.txt",
    }
    assert fingerprints["files"]["bkg:background_knowledge/chemical-gene.txt"]["rows"] == 1


def test_run_summary_aggregation_computes_mean_std_by_config(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
    )
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=2,
        valid_mrr=0.3,
        test_mrr=0.4,
    )

    records = load_run_records([str(tmp_path)])
    assert_unique_config_seed_records(records)
    assert_expected_coverage(
        records,
        expected_configs=["configs/disgenet/reference_bidirectional_eval.yaml"],
        expected_seeds=[1, 2],
    )
    assert_comparable_records(records)
    aggregates = aggregate_records(records)

    assert len(aggregates) == 1
    aggregate = aggregates[0]
    assert aggregate.config_path == "configs/disgenet/reference_bidirectional_eval.yaml"
    assert aggregate.method == "reference_bidirectional_eval"
    assert aggregate.use_gated_fusion is False
    assert aggregate.refinement_cell == "LSTMCell"
    assert aggregate.use_dqap is False
    assert aggregate.seeds == [1, 2]
    assert aggregate.n == 2
    assert aggregate.best_epoch_mean == 7.0
    assert aggregate.metrics["test_mrr_mean"] == 0.30000000000000004
    assert np.isclose(aggregate.metrics["test_mrr_std"], np.sqrt(0.02))


def test_run_summary_comparability_rejects_protocol_mismatch(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
    )
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=2,
        valid_mrr=0.3,
        test_mrr=0.4,
        evaluation_protocol="forward",
    )

    records = load_run_records([str(tmp_path)])

    with pytest.raises(ValueError, match="not comparable"):
        assert_comparable_records(records)


def test_run_summary_comparability_rejects_common_model_hyperparameter_mismatch(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
    )
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=2,
        valid_mrr=0.3,
        test_mrr=0.4,
        number_of_layers=2,
    )

    records = load_run_records([str(tmp_path)])

    with pytest.raises(ValueError, match="not comparable"):
        assert_comparable_records(records)


def test_run_summary_comparability_rejects_data_fingerprint_mismatch(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
        data_fingerprints=_data_fingerprints("a"),
    )
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=2,
        valid_mrr=0.3,
        test_mrr=0.4,
        data_fingerprints=_data_fingerprints("b"),
    )

    records = load_run_records([str(tmp_path)])

    with pytest.raises(ValueError, match="not comparable"):
        assert_comparable_records(records)


def test_run_summary_comparability_rejects_source_fingerprint_mismatch(tmp_path):
    source_state_a = {
        "git_available": True,
        "git_commit": "abc123",
        "git_diff_sha256": "a" * 64,
        "git_untracked_sha256": None,
    }
    source_state_b = {
        "git_available": True,
        "git_commit": "abc123",
        "git_diff_sha256": "b" * 64,
        "git_untracked_sha256": None,
    }
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
        data_fingerprints=_data_fingerprints(),
        source_state=source_state_a,
    )
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=2,
        valid_mrr=0.3,
        test_mrr=0.4,
        data_fingerprints=_data_fingerprints(),
        source_state=source_state_b,
    )

    records = load_run_records([str(tmp_path)])

    with pytest.raises(ValueError, match="not comparable"):
        assert_comparable_records(records)


def test_required_provenance_rejects_legacy_summary_without_source_or_data_fingerprints(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
    )

    records = load_run_records([str(tmp_path)])

    with pytest.raises(ValueError, match="missing required provenance"):
        assert_required_provenance_records(records)


def test_required_provenance_accepts_git_state_and_complete_data_fingerprints(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
        data_fingerprints=_data_fingerprints(),
        source_state={
            "git_available": True,
            "git_commit": "abc123",
            "git_dirty": True,
            "git_status_short": ["M file.py"],
            "git_diff_sha256": "d" * 64,
            "git_untracked_files": [],
            "git_untracked_sha256": None,
        },
    )

    records = load_run_records([str(tmp_path)])

    assert_required_provenance_records(records)


def test_required_provenance_accepts_disgenet_inferred_entities_with_complete_sources(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
        data_fingerprints=_data_fingerprints(entities_exists=False),
        source_state={
            "git_available": True,
            "git_commit": "abc123",
            "git_dirty": True,
            "git_status_short": ["M file.py"],
            "git_diff_sha256": "d" * 64,
            "git_untracked_files": [],
            "git_untracked_sha256": None,
        },
    )

    records = load_run_records([str(tmp_path)])

    assert_required_provenance_records(records)


def test_required_provenance_rejects_missing_background_fingerprint_for_inferred_entities(tmp_path):
    fingerprints = _data_fingerprints(entities_exists=False)
    del fingerprints["files"]["bkg:background_knowledge/chemical-gene.txt"]
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
        data_fingerprints=fingerprints,
        source_state={
            "git_available": True,
            "git_commit": "abc123",
            "git_dirty": True,
            "git_status_short": ["M file.py"],
            "git_diff_sha256": "d" * 64,
            "git_untracked_files": [],
            "git_untracked_sha256": None,
        },
    )

    records = load_run_records([str(tmp_path)])

    with pytest.raises(ValueError, match="missing data fingerprints"):
        assert_required_provenance_records(records)


def test_run_summary_rejects_bounded_pilot_runs_by_default(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
        runtime_limits={
            "max_train_batches": 8,
            "train_batch_sampling": "random",
            "max_eval_queries": 64,
            "eval_query_sampling": "random",
        },
    )

    with pytest.raises(ValueError, match="bounded pilot run"):
        load_run_records([str(tmp_path)])

    records = load_run_records([str(tmp_path)], allow_bounded=True)
    assert records[0].bounded_run is True
    assert records[0].comparable_key.max_train_batches == 8
    assert records[0].comparable_key.max_eval_queries == 64


def test_run_summary_coverage_rejects_missing_expected_seed(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
    )

    records = load_run_records([str(tmp_path)])

    with pytest.raises(ValueError, match="coverage mismatch"):
        assert_expected_coverage(
            records,
            expected_configs=["configs/disgenet/reference_bidirectional_eval.yaml"],
            expected_seeds=[1, 2],
        )


def test_run_summary_rejects_duplicate_config_seed_records(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
    )
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.3,
        test_mrr=0.4,
    )

    records = load_run_records([str(tmp_path)])

    with pytest.raises(ValueError, match="Duplicate run summaries"):
        assert_unique_config_seed_records(records)


def test_run_summary_aggregate_records_method_signature_fields(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/experiment_gfusion_dqap_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.1,
        test_mrr=0.2,
        use_gated_fusion=True,
        use_dqap=True,
    )

    records = load_run_records([str(tmp_path)])
    aggregate = aggregate_records(records)[0]

    assert records[0].use_gated_fusion is True
    assert records[0].refinement_cell == "LSTMCell"
    assert records[0].use_dqap is True
    assert aggregate.use_gated_fusion is True
    assert aggregate.refinement_cell == "LSTMCell"
    assert aggregate.use_dqap is True


def test_metric_plausibility_rejects_near_perfect_mrr_for_paper_tables(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.99,
        test_mrr=0.2,
    )

    records = load_run_records([str(tmp_path)])

    with pytest.raises(ValueError, match="Suspiciously high"):
        assert_metric_plausibility_records(records, max_mrr=0.95, max_h1=0.95)


def test_metric_plausibility_accepts_non_extreme_metrics(tmp_path):
    _write_run_summary(
        tmp_path,
        config_path="configs/disgenet/reference_bidirectional_eval.yaml",
        seed=1,
        valid_mrr=0.4,
        test_mrr=0.3,
    )

    records = load_run_records([str(tmp_path)])

    assert_metric_plausibility_records(records, max_mrr=0.95, max_h1=0.95)
