import pytest
import torch

from biodirfuse.case_study import CaseStudyPredictor
from biodirfuse.case_study.explain import CandidateExplanation
from biodirfuse.case_study.inference import DemoInferenceResult
from biodirfuse.case_study.trace import InferenceTrace, LayerSummary
from biodirfuse.config.parser import load_config
from biodirfuse.training.seeding import set_global_seed

CONFIG_PATH = "configs/mock/template.yaml"

_DEMO_KWARGS = dict(entity="gen1", relation="inverse:disease_gene", top_k=10, hide_known_positives=False)


def _mock_checkpoint_payload() -> dict:
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")
    config = load_config(CONFIG_PATH)
    config.trainer.device = "cpu"
    config.trainer.use_amp = False
    return {
        "model_state_dict": predictor.model.state_dict(),
        "data_loader_state": predictor.data_loader.state_dict(),
        "data_loader_config": config.data_loader.model_dump(),
        "model_config": config.model.model_dump(),
        "trainer_config": config.trainer.model_dump(),
    }


def _write_checkpoint(tmp_path, payload: dict) -> str:
    path = tmp_path / "checkpoint.pt"
    torch.save(payload, path)
    return str(path)


def test_case_study_predictor_exposes_forward_and_inverse_relations():
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")

    labels = predictor.relation_labels

    assert "disease_gene" in labels
    assert "inverse:disease_gene" in labels


def test_case_study_predictor_ranks_candidates_and_marks_known_positives():
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")

    predictions = predictor.predict(
        entity="gen1",
        relation="inverse:disease_gene",
        top_k=10,
        hide_known_positives=False,
        hide_query_entity=True,
    )

    known_disease_candidates = {prediction.entity for prediction in predictions if prediction.known_positive}
    assert {"disease1", "disease2"} <= known_disease_candidates
    assert all(prediction.entity != "gen1" for prediction in predictions)
    assert all("gen1" in prediction.pubmed_query for prediction in predictions)


def test_case_study_predictor_can_hide_known_positives():
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")

    predictions = predictor.predict(
        entity="gen1",
        relation="inverse:disease_gene",
        top_k=10,
        hide_known_positives=True,
        hide_query_entity=True,
    )

    assert predictions
    assert all(not prediction.known_positive for prediction in predictions)
    assert {"disease1", "disease2"}.isdisjoint({prediction.entity for prediction in predictions})


def test_predict_for_demo_rankings_match_predict():
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")

    set_global_seed(7)
    baseline = predictor.predict(**_DEMO_KWARGS)
    set_global_seed(7)
    result = predictor.predict_for_demo(**_DEMO_KWARGS)

    assert isinstance(result, DemoInferenceResult)
    # Visualization must not reorder or re-weight the predictions (8.1, 8.2).
    assert [p.as_dict() for p in baseline] == [p.as_dict() for p in result.predictions]


def test_predict_for_demo_narration_and_explanations_are_full_graph_faithful():
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")

    # Aggressive pruning so the drawn graph is a strict subset of the full one.
    result = predictor.predict_for_demo(**_DEMO_KWARGS, max_nodes_per_layer=1)

    assert isinstance(result.render_trace, InferenceTrace)
    assert result.render_trace.number_of_layers >= 1
    assert all(isinstance(s, LayerSummary) for s in result.layer_summaries)
    assert all(isinstance(e, CandidateExplanation) for e in result.explanations)

    # One explanation per prediction, in the same order (no reordering).
    assert [e.entity_id for e in result.explanations] == [p.entity_id for p in result.predictions]

    # Narration is computed on the FULL graph: every full-graph node enters at
    # exactly one layer, so the entered counts sum to kept + dropped — regardless
    # of whether pruning actually trimmed anything for this query (R8.3, R7.4).
    total_entered = sum(len(s.entered) for s in result.layer_summaries)
    assert total_entered == len(result.render_trace.nodes) + result.render_trace.dropped_nodes


def test_predict_for_demo_render_trace_matches_predict_with_trace_pruning():
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")

    set_global_seed(11)
    _preds, graph = predictor.predict_with_trace(**_DEMO_KWARGS, max_nodes_per_layer=2)
    set_global_seed(11)
    result = predictor.predict_for_demo(**_DEMO_KWARGS, max_nodes_per_layer=2)

    assert {n.entity_id for n in result.render_trace.nodes} == {n.entity_id for n in graph.nodes}


def test_rerank_for_demo_reuses_forward_without_model_call(monkeypatch):
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")
    base = predictor.predict_for_demo(
        entity="gen1", relation="inverse:disease_gene", top_k=10, hide_known_positives=False, hide_query_entity=False
    )
    assert base.forward is not None  # the forward pass is cached for re-ranking
    assert any(p.known_positive for p in base.predictions)  # known positives present unmasked

    def _boom(*args, **kwargs):
        raise AssertionError("rerank_for_demo must not run the model")

    monkeypatch.setattr(predictor, "model", _boom)  # any model call would now raise

    reranked = predictor.rerank_for_demo(base.forward, top_k=10, hide_known_positives=True, hide_query_entity=False)
    # Masking changed which candidates make the top-K — known positives are excluded.
    assert all(not p.known_positive for p in reranked.predictions)
    assert reranked.forward is base.forward  # same cached forward pass reused


def test_predict_marks_query_entity_row():
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")
    qid = predictor._resolve_entity("gen1")
    # Rank over ALL entities (no masking) so the query entity itself appears.
    preds = predictor.predict(
        entity="gen1",
        relation="inverse:disease_gene",
        top_k=predictor.data_loader.number_of_entities,
        hide_known_positives=False,
        hide_query_entity=False,
    )
    query_rows = [p for p in preds if p.entity_id == qid]
    assert query_rows and all(p.is_query for p in query_rows)
    assert all(not p.is_query for p in preds if p.entity_id != qid)


def test_predict_surfaces_curated_association(monkeypatch):
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")

    class _StubEvidence:
        def name(self, entity_id):
            return f"Friendly {entity_id}"

        def support(self, a, b):
            return True, ("12345",), "not associated"

    predictor.evidence = _StubEvidence()  # mock dataset has no real evidence table
    preds = predictor.predict(entity="gen1", relation="inverse:disease_gene", top_k=3, hide_known_positives=False)

    assert preds
    # The curated association label is carried, not collapsed to a generic "supported".
    assert all(p.literature_supported for p in preds)
    assert all(p.evidence_association == "not associated" for p in preds)


def test_case_study_predictor_reports_unknown_entity_with_suggestions():
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")

    with pytest.raises(ValueError, match="Unknown entity 'gen999'"):
        predictor.predict(entity="gen999", relation="gene_drug", top_k=5)


def test_case_study_predictor_can_require_checkpoint():
    with pytest.raises(ValueError, match="Checkpoint path is required"):
        CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu", require_checkpoint=True)


def test_case_study_predictor_loads_valid_checkpoint(tmp_path):
    checkpoint_path = _write_checkpoint(tmp_path, _mock_checkpoint_payload())

    predictor = CaseStudyPredictor.from_artifacts(
        config_path=CONFIG_PATH,
        checkpoint_path=checkpoint_path,
        device="cpu",
        require_checkpoint=True,
    )

    predictions = predictor.predict(entity="gen1", relation="inverse:disease_gene", top_k=3)
    assert predictions
    assert predictor.checkpoint_path == checkpoint_path


def test_case_study_predictor_rejects_checkpoint_without_data_loader_state(tmp_path):
    payload = _mock_checkpoint_payload()
    del payload["data_loader_state"]
    checkpoint_path = _write_checkpoint(tmp_path, payload)

    with pytest.raises(ValueError, match="data_loader_state"):
        CaseStudyPredictor.from_artifacts(
            config_path=CONFIG_PATH,
            checkpoint_path=checkpoint_path,
            device="cpu",
            require_checkpoint=True,
        )


def test_case_study_predictor_allows_legacy_checkpoint_without_data_loader_state_when_requested(tmp_path):
    payload = _mock_checkpoint_payload()
    del payload["data_loader_state"]
    checkpoint_path = _write_checkpoint(tmp_path, payload)

    predictor = CaseStudyPredictor.from_artifacts(
        config_path=CONFIG_PATH,
        checkpoint_path=checkpoint_path,
        device="cpu",
        require_checkpoint=True,
        allow_legacy_without_data_loader_state=True,
    )

    assert predictor.predict(entity="gen1", relation="inverse:disease_gene", top_k=3)
    assert predictor.checkpoint_warnings == (
        "Checkpoint has no data_loader_state; using the deterministic data split from the configured seed.",
    )


def test_case_study_predictor_rejects_incompatible_checkpoint_config(tmp_path):
    payload = _mock_checkpoint_payload()
    payload["model_config"]["hidden_dimension"] = 999
    checkpoint_path = _write_checkpoint(tmp_path, payload)

    with pytest.raises(ValueError, match="model_config.hidden_dimension"):
        CaseStudyPredictor.from_artifacts(
            config_path=CONFIG_PATH,
            checkpoint_path=checkpoint_path,
            device="cpu",
            require_checkpoint=True,
        )
