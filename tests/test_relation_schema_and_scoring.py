import random

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from scripts.training.sanity import _background_file_audit, _pair_overlaps, _split_overlaps, run_training_sanity
from scripts.training.smoke import EpochSmokeResult, assert_comparable_configs, summarize_results

from biodirfuse.config.parser import load_config
from biodirfuse.config.schema import DataloaderConfig, ModelConfig, PipelineConfig, TrainerConfig
from biodirfuse.dataloader.base import LoaderMode
from biodirfuse.dataloader.loader import MockLoader
from biodirfuse.models.embeddings import CPEmbeddings
from biodirfuse.models.gnn import GNNLayer, GNNModel
from biodirfuse.models.refinement import ContextualRelationRefinement
from biodirfuse.training.seeding import set_global_seed
from biodirfuse.training.trainer import Trainer


def _write_full_schema_dataset(root):
    root.mkdir(exist_ok=True)
    (root / "entities.txt").write_text("e0\ne1\ne2\n")
    (root / "relations.txt").write_text("r0\nr1\nrev_r0\nrev_r1\nself_loop\n")
    (root / "train.txt").write_text("e0\tr0\te1\ne2\tr1\te2\n")
    (root / "valid.txt").write_text("e0\tr0\te1\n")
    (root / "test.txt").write_text("e0\tr0\te1\n")


def _loader(
    root,
    evaluation_protocol="forward",
    training_protocol="forward",
    fact_ratio=1.0,
    enable_remove_1hop_edges=False,
):
    np.random.seed(0)
    return MockLoader(
        DataloaderConfig(
            dataset="mock",
            data_path=str(root),
            fact_ratio=fact_ratio,
            enable_remove_1hop_edges=enable_remove_1hop_edges,
            training_protocol=training_protocol,
            evaluation_protocol=evaluation_protocol,
            BKG_list=None,
        )
    )


def test_full_relation_schema_uses_forward_relation_count(tmp_path):
    _write_full_schema_dataset(tmp_path)

    loader = _loader(tmp_path)

    assert loader.number_of_relations == 2
    assert loader.number_of_relation_ids == 5
    assert loader.relation_to_id_mapping["rev_r0"] == 2
    assert loader.relation_to_id_mapping["self_loop"] == 4
    assert set(loader.KG[:, 1].tolist()) == {0, 1, 2, 3, 4}


def test_sanity_reports_runtime_graph_edge_counts(tmp_path):
    _write_full_schema_dataset(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""pipeline:
  data_loader:
    dataset: mock
    data_path: {tmp_path}
    fact_ratio: 1.0
    training_protocol: forward
    evaluation_protocol: bidirectional
  model:
    hidden_dimension: 8
    attention_dimension: 4
    relation_embedding_dimension: 8
    number_of_layers: 1
    number_of_nodes_topk: -1
    number_of_edges_topk: -1
    activation_function: tanh
    gate: LSTM
    Lambda: 0.7
    use_gated_fusion: false
    use_dqap: false
    use_n3_regularization: false
    initial_size: 0.1
  trainer:
    device: cpu
    use_amp: false
    eval_batch_size: 1
""",
        encoding="utf-8",
    )

    report = run_training_sanity(str(config_path), max_queries=1, save_dir=str(tmp_path / "sanity_results"))

    assert report.graph_shape_ok is True
    assert report.training_graph_edges == 2 * report.background_triples + report.number_of_entities
    assert (
        report.evaluation_graph_edges
        == 2 * (report.background_triples + report.train_forward_triples) + report.number_of_entities
    )


def test_unvisited_entities_receive_cp_fallback_score(tmp_path):
    _write_full_schema_dataset(tmp_path)
    loader = _loader(tmp_path)
    e0 = loader.entity_to_id_mapping["e0"]
    e2 = loader.entity_to_id_mapping["e2"]

    nodes, _, _ = loader.get_neighbors(np.array([[0, e0]]), mode=LoaderMode.VALID)
    assert e2 not in nodes[:, 1].tolist()

    torch.manual_seed(0)
    model = GNNModel(
        config=ModelConfig(
            hidden_dimension=8,
            attention_dimension=4,
            relation_embedding_dimension=8,
            number_of_layers=1,
            number_of_nodes_topk=-1,
            number_of_edges_topk=-1,
            activation_function="tanh",
            gate="LSTM",
            Lambda=0.7,
            use_gated_fusion=False,
            use_dqap=False,
            use_n3_regularization=False,
            initial_size=0.1,
        ),
        data_loader=loader,
    )

    with torch.no_grad():
        scores, _ = model(torch.tensor([e0]), torch.tensor([0]), mode=LoaderMode.VALID)

    assert scores.shape == (1, loader.number_of_entities)
    assert scores[0, e2].item() != 0.0


def _gnn_layer(number_of_nodes_topk):
    refinement = ContextualRelationRefinement(
        hidden_dimension=4,
        relation_embedding_dimension=4,
        cell_type="LSTMCell",
    )
    embeddings = CPEmbeddings(
        number_of_entities=3,
        number_of_relations=1,
        hidden_dimension=4,
        relation_embedding_dimension=4,
        refinement_module=refinement,
        initial_size=0.1,
    )
    return GNNLayer(
        hidden_dimension=4,
        attention_dimension=3,
        number_of_relations=1,
        number_of_entities=3,
        refinement_module=refinement,
        cp_embedding=embeddings,
        number_of_nodes_topk=number_of_nodes_topk,
        number_of_edges_topk=-1,
        activation_function=torch.tanh,
    )


def test_gnn_layer_sampling_masks_stay_on_active_device():
    query_subjects = torch.tensor([0])
    query_relations = torch.tensor([0])
    hidden_states = torch.randn(3, 4)
    nodes = torch.tensor([[0, 0], [0, 1], [0, 2]])
    edges = torch.tensor(
        [
            [0, 0, 0, 1, 0, 1],
            [0, 0, 0, 2, 0, 2],
            [0, 0, 2, 0, 0, 0],
        ]
    )
    old_nodes_new_idx = torch.tensor([0])

    _, no_sampling_nodes, no_sampling_mask, _ = _gnn_layer(number_of_nodes_topk=-1)(
        query_subjects,
        query_relations,
        hidden_states,
        edges,
        nodes,
        old_nodes_new_idx,
        batch_size=1,
    )
    _, sampled_nodes, sampled_mask, _ = _gnn_layer(number_of_nodes_topk=1)(
        query_subjects,
        query_relations,
        hidden_states,
        edges,
        nodes,
        old_nodes_new_idx,
        batch_size=1,
    )

    assert no_sampling_mask.device == no_sampling_nodes.device
    assert sampled_mask.device == sampled_nodes.device


def test_loader_accepts_space_or_tab_delimited_split_files(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "entities.txt").write_text("e0\ne1\ne2\n")
    (tmp_path / "relations.txt").write_text("r0\nr1\n")
    (tmp_path / "train.txt").write_text("e0\tr0\te1\ne1 r1 e2\n")
    (tmp_path / "valid.txt").write_text("e0 r0 e1\n")
    (tmp_path / "test.txt").write_text("e1\tr1\te2\n")

    loader = _loader(tmp_path)

    assert loader.train_triples == [[0, 0, 1], [1, 1, 2]]
    assert loader.valid_triples == [[0, 0, 1]]
    assert loader.test_triples == [[1, 1, 2]]


def test_loader_preserves_tab_delimited_relation_names_with_spaces(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "entities.txt").write_text("drug\ngene\n")
    (tmp_path / "relations.txt").write_text("not associated\n")
    (tmp_path / "train.txt").write_text("drug\tnot associated\tgene\n")
    (tmp_path / "valid.txt").write_text("drug\tnot associated\tgene\n")
    (tmp_path / "test.txt").write_text("drug\tnot associated\tgene\n")

    loader = _loader(tmp_path)

    assert loader.relation_to_id_mapping["not associated"] == 0
    assert loader.train_triples == [[0, 0, 1]]


def test_bidirectional_evaluation_protocol_adds_inverse_queries_and_filters(tmp_path):
    _write_full_schema_dataset(tmp_path)

    loader = _loader(tmp_path, evaluation_protocol="bidirectional")
    e0 = loader.entity_to_id_mapping["e0"]
    e1 = loader.entity_to_id_mapping["e1"]

    query_to_answers = {
        tuple(query): set(answer.tolist())
        for query, answer in zip(loader.valid_queries, loader.valid_answers, strict=True)
    }

    assert query_to_answers[(e0, 0)] == {e1}
    assert query_to_answers[(e1, loader.number_of_relations)] == {e0}
    assert e0 in loader.filters[(e1, loader.number_of_relations)]


def test_bidirectional_training_protocol_adds_inverse_train_queries_without_invalid_filters(tmp_path):
    _write_full_schema_dataset(tmp_path)

    loader = _loader(tmp_path, training_protocol="bidirectional", fact_ratio=0.0)
    e0 = loader.entity_to_id_mapping["e0"]
    e1 = loader.entity_to_id_mapping["e1"]

    assert set(loader.train_forward_data[:, 1].tolist()) == {0, 1}
    assert set(loader.train_data[:, 1].tolist()) == {0, 1, 2, 3}
    assert all(relation_id < 2 * loader.number_of_relations for _, relation_id in loader.filters.keys())
    assert e1 in loader.filters[(e0, 0)]
    assert e0 in loader.filters[(e1, loader.number_of_relations)]


def test_remove_1hop_edges_uses_forward_training_pairs_only(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "entities.txt").write_text("e0\ne1\n")
    (tmp_path / "relations.txt").write_text("r0\nr1\nrev_r0\nrev_r1\nself_loop\n")
    (tmp_path / "train.txt").write_text("e0\tr0\te1\ne1\tr1\te0\n")
    (tmp_path / "valid.txt").write_text("e0\tr0\te1\n")
    (tmp_path / "test.txt").write_text("e0\tr0\te1\n")

    loader = _loader(
        tmp_path,
        training_protocol="bidirectional",
        fact_ratio=0.5,
        enable_remove_1hop_edges=True,
    )

    assert len(loader.bkg_data) == 1
    assert tuple(loader.bkg_data[0, [0, 2]]) != tuple(loader.train_forward_data[0, [0, 2]])


def test_forward_evaluation_protocol_keeps_reference_inverse_queries_out(tmp_path):
    _write_full_schema_dataset(tmp_path)

    loader = _loader(tmp_path)
    e1 = loader.entity_to_id_mapping["e1"]

    queries = {tuple(query) for query in loader.valid_queries}

    assert (e1, loader.number_of_relations) not in queries
    assert e1 in loader.filters[(loader.entity_to_id_mapping["e0"], 0)]
    assert loader.entity_to_id_mapping["e0"] in loader.filters[(e1, loader.number_of_relations)]


def test_shuffle_train_data_rebuilds_filters(tmp_path):
    _write_full_schema_dataset(tmp_path)
    loader = _loader(tmp_path)
    e0 = loader.entity_to_id_mapping["e0"]
    e1 = loader.entity_to_id_mapping["e1"]

    loader.filters.clear()
    loader.shuffle_train_data()

    assert e1 in loader.filters[(e0, 0)]
    assert e0 in loader.filters[(e1, loader.number_of_relations)]


def test_trainer_evaluate_supports_bounded_query_subset(tmp_path):
    _write_full_schema_dataset(tmp_path)
    trainer = Trainer(
        data_loader_config=DataloaderConfig(
            dataset="mock",
            data_path=str(tmp_path),
            fact_ratio=1.0,
            BKG_list=None,
        ),
        model_config=ModelConfig(
            hidden_dimension=8,
            attention_dimension=4,
            relation_embedding_dimension=8,
            number_of_layers=1,
            number_of_nodes_topk=-1,
            number_of_edges_topk=-1,
            activation_function="tanh",
            gate="LSTM",
            Lambda=0.7,
            use_gated_fusion=False,
            use_dqap=False,
            use_n3_regularization=False,
            initial_size=0.1,
        ),
        config=TrainerConfig(device="cpu", use_amp=False, eval_batch_size=1),
    )

    metrics = trainer.evaluate(LoaderMode.VALID, max_queries=1)

    assert metrics["mrr"] >= 0.0
    with pytest.raises(ValueError, match="max_queries"):
        trainer.evaluate(LoaderMode.VALID, max_queries=0)


def test_trainer_query_subset_can_be_seeded_randomly():
    first = Trainer._select_query_indices(number_of_queries=20, max_queries=5, query_seed=123)
    second = Trainer._select_query_indices(number_of_queries=20, max_queries=5, query_seed=123)
    spaced = Trainer._select_query_indices(number_of_queries=20, max_queries=5)

    np.testing.assert_array_equal(first, second)
    assert len(first) == 5
    assert len(set(first.tolist())) == 5
    assert np.all(first[:-1] <= first[1:])
    assert not np.array_equal(first, spaced)


def test_trainer_train_supports_bounded_batches(tmp_path):
    _write_full_schema_dataset(tmp_path)
    trainer = Trainer(
        data_loader_config=DataloaderConfig(
            dataset="mock",
            data_path=str(tmp_path),
            fact_ratio=0.0,
            BKG_list=None,
        ),
        model_config=ModelConfig(
            hidden_dimension=8,
            attention_dimension=4,
            relation_embedding_dimension=8,
            number_of_layers=1,
            number_of_nodes_topk=-1,
            number_of_edges_topk=-1,
            activation_function="tanh",
            gate="LSTM",
            Lambda=0.7,
            use_gated_fusion=False,
            use_dqap=False,
            use_n3_regularization=False,
            initial_size=0.1,
        ),
        config=TrainerConfig(device="cpu", use_amp=False, batch_size=1),
    )

    loss = trainer.train(max_batches=1)

    assert loss >= 0.0
    with pytest.raises(ValueError, match="max_batches"):
        trainer.train(max_batches=0)


def test_trainer_batch_subset_can_be_seeded_randomly():
    first = Trainer._select_batch_indices(number_of_batches=20, max_batches=5, batch_seed=123)
    second = Trainer._select_batch_indices(number_of_batches=20, max_batches=5, batch_seed=123)
    prefix = Trainer._select_batch_indices(number_of_batches=20, max_batches=5)

    np.testing.assert_array_equal(first, second)
    assert len(first) == 5
    assert len(set(first.tolist())) == 5
    assert not np.array_equal(first, prefix)


def test_nan_parameter_replacement_preserves_rng_when_parameters_are_finite():
    torch.manual_seed(123)
    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    before = torch.random.get_rng_state()

    replaced = Trainer._replace_nan_parameters([parameter], count_replaced=True)

    after = torch.random.get_rng_state()
    assert replaced == 0
    assert torch.equal(before, after)
    torch.testing.assert_close(parameter, torch.tensor([1.0, 2.0]))


def test_nan_parameter_replacement_updates_only_nan_values():
    torch.manual_seed(123)
    parameter = torch.nn.Parameter(torch.tensor([float("nan"), 2.0]))

    replaced = Trainer._replace_nan_parameters([parameter], count_replaced=True)

    assert replaced == 1
    assert torch.isfinite(parameter).all()
    assert parameter[1].item() == 2.0


def test_trainer_build_filters_accepts_rebuilt_filter_sets(tmp_path):
    _write_full_schema_dataset(tmp_path)
    trainer = Trainer(
        data_loader_config=DataloaderConfig(
            dataset="mock",
            data_path=str(tmp_path),
            fact_ratio=1.0,
            BKG_list=None,
        ),
        model_config=ModelConfig(
            hidden_dimension=8,
            attention_dimension=4,
            relation_embedding_dimension=8,
            number_of_layers=1,
            number_of_nodes_topk=-1,
            number_of_edges_topk=-1,
            activation_function="tanh",
            gate="LSTM",
            Lambda=0.7,
            use_gated_fusion=False,
            use_dqap=False,
            use_n3_regularization=False,
            initial_size=0.1,
        ),
        config=TrainerConfig(device="cpu", use_amp=False),
    )
    e0 = trainer.data_loader.entity_to_id_mapping["e0"]
    e1 = trainer.data_loader.entity_to_id_mapping["e1"]

    trainer.data_loader.shuffle_train_data()
    filters = trainer._build_filters(np.array([e0]), np.array([0]), trainer.data_loader.number_of_entities)

    assert filters[0, e1] == 1.0


def test_checkpoint_stores_full_experiment_config(tmp_path):
    _write_full_schema_dataset(tmp_path)
    trainer = Trainer(
        data_loader_config=DataloaderConfig(
            dataset="mock",
            data_path=str(tmp_path),
            fact_ratio=1.0,
            training_protocol="bidirectional",
            evaluation_protocol="bidirectional",
            BKG_list=None,
        ),
        model_config=ModelConfig(
            hidden_dimension=8,
            attention_dimension=4,
            relation_embedding_dimension=8,
            number_of_layers=1,
            number_of_nodes_topk=-1,
            number_of_edges_topk=-1,
            activation_function="tanh",
            gate="LSTM",
            Lambda=0.7,
            use_gated_fusion=False,
            use_dqap=False,
            use_n3_regularization=False,
            initial_size=0.1,
        ),
        config=TrainerConfig(device="cpu", use_amp=False, save_dir=str(tmp_path / "results")),
    )

    run_state = {
        "epoch": 3,
        "best_epoch": 2,
        "best_val_mrr": 0.25,
        "best_valid": {"mrr": 0.25},
        "best_test": {"mrr": 0.2},
    }
    checkpoint_path = trainer.save_checkpoint(tag="test", kind="latest", extra_state=run_state)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    assert checkpoint["data_loader_config"]["training_protocol"] == "bidirectional"
    assert checkpoint["data_loader_config"]["evaluation_protocol"] == "bidirectional"
    assert checkpoint["model_config"]["use_gated_fusion"] is False
    assert checkpoint["trainer_config"]["device"] == "cpu"
    assert checkpoint["scheduler_state_dict"]
    assert checkpoint["run_state"] == run_state
    loaded_checkpoint = trainer.load_checkpoint(checkpoint_path)
    assert loaded_checkpoint["run_state"]["epoch"] == 3


def test_load_config_resolves_nested_base_files(tmp_path):
    (tmp_path / "base.yaml").write_text(
        """pipeline:
  data_loader:
    dataset: mock
    data_path: /tmp/mock
    evaluation_protocol: forward
  model:
    use_gated_fusion: false
    use_dqap: false
  trainer:
    device: cpu
    num_epochs: 7
""",
        encoding="utf-8",
    )
    (tmp_path / "experiment.yaml").write_text(
        """__base__: base.yaml

pipeline:
  model:
    use_gated_fusion: true
""",
        encoding="utf-8",
    )
    (tmp_path / "bidirectional.yaml").write_text(
        """__base__: experiment.yaml

pipeline:
  data_loader:
    evaluation_protocol: bidirectional
""",
        encoding="utf-8",
    )

    config = load_config(str(tmp_path / "bidirectional.yaml"))

    assert config.data_loader.dataset == "mock"
    assert config.data_loader.evaluation_protocol == "bidirectional"
    assert config.model.use_gated_fusion is True
    assert config.model.use_dqap is False
    assert config.trainer.num_epochs == 7


def test_load_config_rejects_unknown_experiment_fields(tmp_path):
    (tmp_path / "bad.yaml").write_text(
        """pipeline:
  data_loader:
    dataset: mock
    data_path: /tmp/mock
    ignored_switch: true
  model:
    use_gated_fusion: false
    use_dqap: false
  trainer:
    device: cpu
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        load_config(str(tmp_path / "bad.yaml"))


def test_smoke_summary_groups_by_config_and_epoch():
    results = [
        EpochSmokeResult(
            config_path="a.yaml",
            dataset="disgenet",
            training_protocol="bidirectional",
            evaluation_protocol="bidirectional",
            seed=1,
            epoch=1,
            loss_sum=10.0,
            train_seconds=1.0,
            eval_seconds=1.0,
            valid_mrr=0.2,
            valid_h1=0.1,
            valid_h10=0.3,
            test_mrr=0.4,
            test_h1=0.2,
            test_h10=0.5,
        ),
        EpochSmokeResult(
            config_path="a.yaml",
            dataset="disgenet",
            training_protocol="bidirectional",
            evaluation_protocol="bidirectional",
            seed=2,
            epoch=1,
            loss_sum=14.0,
            train_seconds=1.0,
            eval_seconds=1.0,
            valid_mrr=0.4,
            valid_h1=0.3,
            valid_h10=0.5,
            test_mrr=0.6,
            test_h1=0.4,
            test_h10=0.7,
        ),
    ]

    summaries = summarize_results(results)

    assert len(summaries) == 1
    summary = summaries[0]
    assert summary.config_path == "a.yaml"
    assert summary.training_protocol == "bidirectional"
    assert summary.evaluation_protocol == "bidirectional"
    assert summary.seeds == [1, 2]
    assert summary.n == 2
    assert summary.loss_sum_mean == 12.0
    assert np.isclose(summary.loss_sum_std, np.sqrt(8.0))
    assert summary.valid_mrr_mean == 0.30000000000000004
    assert np.isclose(summary.test_h10_std, np.sqrt(0.02))


def test_sanity_reports_exact_split_overlaps(tmp_path):
    _write_full_schema_dataset(tmp_path)
    loader = _loader(tmp_path)

    overlaps = {overlap.comparison: overlap for overlap in _split_overlaps(loader)}

    assert overlaps["valid_vs_bkg"].overlap_count == 1
    assert overlaps["test_vs_bkg"].overlap_count == 1
    assert overlaps["valid_vs_test"].overlap_count == 1
    assert overlaps["valid_vs_bkg"].examples == [(0, 0, 1)]
    assert overlaps["valid_vs_train"].overlap_count == 0


def test_sanity_reports_pair_overlaps_as_advisory(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "entities.txt").write_text("e0\ne1\ne2\n")
    (tmp_path / "relations.txt").write_text("r0\nr1\n")
    (tmp_path / "train.txt").write_text("e0\tr1\te1\n")
    (tmp_path / "valid.txt").write_text("e0\tr0\te1\n")
    (tmp_path / "test.txt").write_text("e2\tr0\te1\n")
    loader = _loader(tmp_path)

    triple_overlaps = {overlap.comparison: overlap for overlap in _split_overlaps(loader)}
    pair_overlaps = {overlap.comparison: overlap for overlap in _pair_overlaps(loader)}

    assert triple_overlaps["valid_vs_bkg"].overlap_count == 0
    assert pair_overlaps["valid_vs_bkg"].overlap_count == 1
    assert pair_overlaps["valid_vs_bkg"].examples == [(0, 1)]


def test_background_file_audit_reports_complete_and_reference_legacy_counts(tmp_path):
    background_dir = tmp_path / "background_knowledge"
    background_dir.mkdir()
    (background_dir / "first.txt").write_text("h1\tr\tt1\nh2\tr\tt1\nh3\tr\tt2\n", encoding="utf-8")
    (background_dir / "second.txt").write_text("h4\tr\tt2\nh5\tr\tt3\n", encoding="utf-8")

    config = PipelineConfig(
        data_loader=DataloaderConfig(
            dataset="mock",
            data_path=str(tmp_path),
            max_BKG_triples=2,
            BKG_list=[
                "background_knowledge/first.txt",
                "background_knowledge/second.txt",
            ],
        ),
        model=ModelConfig(),
        trainer=TrainerConfig(),
    )

    audits = _background_file_audit(config)

    assert [audit.file_name for audit in audits] == [
        "background_knowledge/first.txt",
        "background_knowledge/second.txt",
    ]
    assert [audit.total_rows for audit in audits] == [3, 2]
    assert [audit.loaded_rows_after_cap for audit in audits] == [2, 2]
    assert [audit.reference_legacy_rows_after_cap for audit in audits] == [2, 1]


def test_smoke_comparability_guard_rejects_protocol_mismatch(tmp_path):
    (tmp_path / "base.yaml").write_text(
        """pipeline:
  data_loader:
    dataset: mock
    data_path: /tmp/mock
    fact_ratio: 0.9
    evaluation_protocol: forward
  model:
    use_gated_fusion: false
    use_dqap: false
  trainer:
    device: cpu
""",
        encoding="utf-8",
    )
    (tmp_path / "same.yaml").write_text(
        """__base__: base.yaml

pipeline:
  model:
    use_gated_fusion: true
""",
        encoding="utf-8",
    )
    (tmp_path / "bidirectional.yaml").write_text(
        """__base__: base.yaml

pipeline:
  data_loader:
    evaluation_protocol: bidirectional
""",
        encoding="utf-8",
    )
    (tmp_path / "bidirectional_train.yaml").write_text(
        """__base__: base.yaml

pipeline:
  data_loader:
    training_protocol: bidirectional
""",
        encoding="utf-8",
    )

    assert_comparable_configs([str(tmp_path / "base.yaml"), str(tmp_path / "same.yaml")])
    with pytest.raises(ValueError, match="not comparable"):
        assert_comparable_configs([str(tmp_path / "base.yaml"), str(tmp_path / "bidirectional.yaml")])
    with pytest.raises(ValueError, match="not comparable"):
        assert_comparable_configs([str(tmp_path / "base.yaml"), str(tmp_path / "bidirectional_train.yaml")])


def test_set_global_seed_resets_python_numpy_and_torch_rngs():
    set_global_seed(123)
    first = (random.random(), np.random.random(), torch.rand(1).item())

    set_global_seed(123)
    second = (random.random(), np.random.random(), torch.rand(1).item())

    assert first == second
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cudnn.deterministic is True
