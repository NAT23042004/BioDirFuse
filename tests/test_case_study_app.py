import importlib
import importlib.util
import sys

import pytest
import torch

from biodirfuse.case_study import CaseStudyPredictor
from biodirfuse.case_study.datasets import DatasetSpec, PredictorManager
from biodirfuse.case_study.inference import CandidatePrediction
from biodirfuse.config.parser import load_config

pytestmark = pytest.mark.skipif(importlib.util.find_spec("gradio") is None, reason="Gradio is not installed")

CONFIG_PATH = "configs/mock/template.yaml"
MOCK_SPEC = DatasetSpec("mock", "Mock Dataset", CONFIG_PATH, "MOCK")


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


def _write_checkpoint(tmp_path) -> str:
    path = tmp_path / "checkpoint.pt"
    torch.save(_mock_checkpoint_payload(), path)
    return str(path)


def _clear_env(monkeypatch):
    import os

    for key in list(os.environ):
        if key.startswith("CASE_STUDY_"):
            monkeypatch.delenv(key, raising=False)


def _fresh_app(monkeypatch):
    _clear_env(monkeypatch)
    sys.modules.pop("app", None)
    return importlib.import_module("app")


def _mock_manager(tmp_path, monkeypatch):
    monkeypatch.setenv("CASE_STUDY_MOCK_CHECKPOINT", _write_checkpoint(tmp_path))
    return PredictorManager(device="cpu", specs=(MOCK_SPEC,))


def _last(generator):
    result = None
    for result in generator:  # noqa: B007
        pass
    return result


def test_format_rows_includes_name_and_evidence_columns(monkeypatch):
    app = _fresh_app(monkeypatch)
    preds = [
        CandidatePrediction(
            rank=1,
            entity_id=2,
            entity="PA1",
            score=0.5,
            known_positive=True,
            pubmed_query="q1",
            entity_name="Adalimumab",
            literature_supported=True,
            evidence_pmids=("123", "456"),
            evidence_association="associated",
        ),
        CandidatePrediction(rank=2, entity_id=3, entity="PA2", score=0.4, known_positive=False, pubmed_query="q2"),
    ]
    rows = app._format_rows(preds)

    # Headers gained name / evidence / pmids and each row matches their width (R4.2, R4.3).
    assert {"name", "evidence", "pmids"} <= set(app.RESULT_HEADERS)
    assert all(len(row) == len(app.RESULT_HEADERS) for row in rows)

    r1 = dict(zip(app.RESULT_HEADERS, rows[0], strict=False))
    assert r1["name"] == "Adalimumab"
    assert r1["evidence"] == "associated"  # the curated association, not a generic label
    assert "123" in r1["pmids"] and "456" in r1["pmids"]

    r2 = dict(zip(app.RESULT_HEADERS, rows[1], strict=False))
    assert r2["name"] == "PA2"  # falls back to the raw id when no curated name
    assert "novel" in r2["evidence"].lower()


def test_evidence_column_reflects_curated_association_faithfully(monkeypatch):
    app = _fresh_app(monkeypatch)

    def _label(association, supported, pmids=()):
        pred = CandidatePrediction(
            rank=1,
            entity_id=1,
            entity="E",
            score=0.1,
            known_positive=False,
            pubmed_query="q",
            literature_supported=supported,
            evidence_pmids=pmids,
            evidence_association=association,
        )
        return dict(zip(app.RESULT_HEADERS, app._format_rows([pred])[0], strict=False))["evidence"]

    # The real curated label is shown — including negative/ambiguous findings (not hidden as "supported").
    assert _label("associated", True) == "associated"
    assert _label("ambiguous", True) == "ambiguous"
    assert _label("not associated", True) == "not associated"
    # In the curated table but with no association recorded.
    assert "curated" in _label(None, True).lower()
    # Absent from the curated table.
    assert _label(None, False) == "novel hypothesis"


def test_demo_states_evidence_is_offline_curated(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    demo = app.create_demo(manager)
    texts = [getattr(b, "value", None) for b in demo.blocks.values()]
    texts = [t for t in texts if isinstance(t, str)]
    assert any("offline curated" in t.lower() for t in texts)  # R4.4


def test_default_dataset_prefers_pharmgkb(monkeypatch):
    app = _fresh_app(monkeypatch)
    # PharmGKB has fewer propagation layers + literature evidence -> cleaner default.
    assert app._default_dataset_key([("Disease–Gene", "disgenet"), ("PharmGKB", "pharmgkb")]) == "pharmgkb"
    assert app._default_dataset_key([("Disease–Gene", "disgenet")]) == "disgenet"
    assert app._default_dataset_key([]) is None


def test_app_with_no_datasets_builds_disabled_demo(monkeypatch):
    app = _fresh_app(monkeypatch)
    manager = PredictorManager(device="cpu", specs=(MOCK_SPEC,))  # no checkpoint env -> unavailable
    demo = app.create_demo(manager)
    values = [getattr(block, "value", None) for block in demo.blocks.values()]
    assert "Load model" not in values  # no artifact controls


def test_app_dataset_dropdown_and_no_artifact_controls(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    demo = app.create_demo(manager)

    labels = {getattr(block, "label", None) for block in demo.blocks.values()}
    relation_dropdown = next(
        block for block in demo.blocks.values() if getattr(block, "label", None) == "Query relation"
    )
    relation_choices = {c[0] if isinstance(c, tuple) else c for c in relation_dropdown.choices}

    assert "Dataset" in labels
    assert "disease_gene" in relation_choices
    assert "Config path" not in labels
    assert "Checkpoint path" not in labels
    assert "Device" not in labels


def test_on_dataset_change_updates_relations(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    relation_update, _entity_update, rows, graph, load_status, _button, pred_status = app.on_dataset_change("mock")
    choices = {c[0] if isinstance(c, tuple) else c for c in relation_update["choices"]}
    assert "disease_gene" in choices
    # The dataset banner reflects the newly selected dataset (not a stale one).
    assert "mock" in load_status.lower() or "loaded" in load_status.lower()
    # Switching clears the previous query's table, graph, and status.
    assert rows == [] and graph == "" and pred_status == ""


def test_rank_candidates_uses_selected_dataset(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    rows, status, graph_html, demo = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 5, False, True))
    assert rows
    assert "propagation layers" in status
    assert "<iframe" in graph_html and "vis-network" in graph_html
    assert "gen1" in graph_html  # query entity appears in the reasoning graph
    assert demo is not None  # DemoInferenceResult is carried as the 4th output (gr.State)


def test_rank_candidates_prompts_for_entity_when_empty(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    rows, status, graph, demo = _last(app.rank_candidates("mock", "   ", "inverse:disease_gene", 5, True, True))
    # Toggling a checkbox before entering an entity is benign, not an error dump.
    assert rows == [] and graph == "" and demo is None
    assert "enter" in status.lower() and "entity" in status.lower()
    assert "failed" not in status.lower()


def test_rank_candidates_is_deterministic_so_toggles_are_clean(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    r1, *_ = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 5, True, True))
    r2, *_ = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 5, True, True))
    # Same query => identical results, so a checkbox toggle changes only the filtered rows.
    assert r1 == r2


def test_rank_candidates_status_reports_ranking_exclusions(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    _r, status_on, _g, _d = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 10, True, True))
    _r, status_off, _g, _d = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 10, False, False))

    assert "excluded from ranking" in status_on.lower()
    assert "ranking over all" in status_off.lower()
    assert status_on != status_off


def test_rank_candidates_masks_known_positives_in_ranking(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    # Filtered ranking: the top-K excludes known positives entirely (novel-candidate view).
    rows, _status, _g, demo = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 10, True, True))
    assert all(not p.known_positive for p in demo.predictions)
    kp_col = app.RESULT_HEADERS.index("known_positive")
    assert all(r[kp_col] == "no" for r in rows)
    # Filters off => known positives included in the ranking.
    *_, demo_off = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 10, False, False))
    assert any(p.known_positive for p in demo_off.predictions)


def test_on_filter_change_reranks_from_cache_without_model_run(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "MANAGER", manager)
    # Initial ranking with filters OFF, so known positives are present.
    *_, demo = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 10, False, False))
    assert any(p.known_positive for p in demo.predictions)
    assert demo.forward is not None

    predictor = manager.get("mock")

    def _boom(*args, **kwargs):
        raise AssertionError("toggling must re-rank from cache, not re-run the model")

    monkeypatch.setattr(predictor, "model", _boom)

    rows, _status, graph, state = _last(
        app.on_filter_change(demo, "mock", "gen1", "inverse:disease_gene", 10, True, True)
    )
    # Re-ranked from the cached forward pass: known positives now excluded, graph rebuilt.
    assert all(not p.known_positive for p in state.predictions)
    kp_col = app.RESULT_HEADERS.index("known_positive")
    assert all(r[kp_col] == "no" for r in rows)
    assert "<iframe" in graph
    assert state.forward is demo.forward  # same cached forward pass reused


def test_on_filter_change_runs_ranking_when_no_state(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    # No prior "Rank candidates" click (state is None) but a valid entity is present.
    rows, _status, graph, state = _last(
        app.on_filter_change(None, "mock", "gen1", "inverse:disease_gene", 10, True, True)
    )
    assert state is not None  # ranking was run on toggle
    assert "<iframe" in graph and rows is not None


def test_on_filter_change_prompts_for_entity_when_no_state_and_no_entity(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    rows, status, _graph, state = _last(
        app.on_filter_change(None, "mock", "   ", "inverse:disease_gene", 10, True, True)
    )
    assert rows == [] and state is None
    assert "enter" in status.lower()


def test_rank_candidates_fails_for_unavailable_dataset(monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", PredictorManager(device="cpu", specs=(MOCK_SPEC,)))
    rows, status, graph_html, demo = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 5, True, True))
    assert rows == []
    assert "failed to load" in status.lower() or "unavailable" in status.lower()
    assert graph_html == ""
    assert demo is None  # no state when the model is unavailable


def test_rank_candidates_carries_demo_result_state_and_uses_predict_for_demo(tmp_path, monkeypatch):
    from biodirfuse.case_study.inference import DemoInferenceResult

    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    # Both filters off so the displayed rows equal the full ranking.
    rows, status, graph_html, demo = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 5, False, False))
    assert isinstance(demo, DemoInferenceResult)
    # The visualization carries explanations and the inference-html selector/panel.
    assert [e.entity_id for e in demo.explanations] == [p.entity_id for p in demo.predictions]
    assert 'id="candidate"' in __import__("html").unescape(graph_html)
    assert len(rows) == len(demo.predictions)


def test_demo_has_only_hide_known_positives_checkbox(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    demo = app.create_demo(manager)
    checkbox_labels = {getattr(b, "label", None) for b in demo.blocks.values() if type(b).__name__ == "Checkbox"}
    assert "Hide known positives" in checkbox_labels
    assert "Hide query entity" not in checkbox_labels  # removed; query is always excluded


def test_demo_has_state_component(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    demo = app.create_demo(manager)
    assert any(type(block).__name__ == "State" for block in demo.blocks.values())


def _row_for(app, entity):
    row = [None] * len(app.RESULT_HEADERS)
    row[app.RESULT_HEADERS.index("candidate")] = entity
    return row


def test_candidate_id_for_row_matches_by_candidate_value(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    *_, demo = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 5, False, False))
    target = demo.explanations[0]

    # Matched by the candidate value, so it stays correct even when rows are filtered (R4.1).
    assert app._candidate_id_for_row(_row_for(app, target.entity), demo) == target.entity_id
    # Unknown candidate / missing state / empty row are no-ops, never a wrong id.
    assert app._candidate_id_for_row(_row_for(app, "does-not-exist"), demo) is None
    assert app._candidate_id_for_row(_row_for(app, target.entity), None) is None
    assert app._candidate_id_for_row(None, demo) is None


def test_on_candidate_select_returns_id_or_noop(tmp_path, monkeypatch):
    from types import SimpleNamespace

    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    *_, demo = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 5, False, False))
    target = demo.explanations[0]

    res = app.on_candidate_select(SimpleNamespace(row_value=_row_for(app, target.entity)), demo)
    assert res == target.entity_id
    # No ranking yet -> no-op (not an id), so nothing is focused.
    noop = app.on_candidate_select(SimpleNamespace(row_value=None), None)
    assert not isinstance(noop, int)


def test_visualization_does_not_change_rankings_end_to_end(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from biodirfuse.training.seeding import set_global_seed

    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "MANAGER", manager)
    predictor = manager.get("mock")
    # rank_candidates ranks unmasked; with both filters off the table is the full ranking.
    kwargs = dict(
        entity="gen1", relation="inverse:disease_gene", top_k=5, hide_known_positives=False, hide_query_entity=False
    )

    # Baseline ranking straight from predict, under the demo's deterministic seed.
    set_global_seed(app.DEMO_SEED)
    baseline = predictor.predict(**kwargs)

    # The same query through the app's rank_candidates (which reseeds to DEMO_SEED itself).
    rows, _status, _graph_html, demo = _last(
        app.rank_candidates("mock", "gen1", "inverse:disease_gene", 5, False, False)
    )

    # What the table/state show is exactly the baseline ranking — order and scores (R8.1).
    assert [p.entity for p in baseline] == [p.entity for p in demo.predictions]
    assert [p.score for p in baseline] == [p.score for p in demo.predictions]
    cand_col = app.RESULT_HEADERS.index("candidate")
    rank_col = app.RESULT_HEADERS.index("rank")
    assert [row[cand_col] for row in rows] == [p.entity for p in baseline]
    assert [row[rank_col] for row in rows] == [p.rank for p in baseline]

    # Selecting every candidate must not reorder or re-weight anything (R8.2).
    before = [(p.rank, p.entity, p.score) for p in demo.predictions]
    for prediction in demo.predictions:
        app.on_candidate_select(SimpleNamespace(row_value=_row_for(app, prediction.entity)), demo)
    after = [(p.rank, p.entity, p.score) for p in demo.predictions]
    assert before == after


def test_table_select_focuses_without_reinference(tmp_path, monkeypatch):
    from types import SimpleNamespace

    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "MANAGER", manager)
    *_, demo = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 5, False, False))

    # After ranking, make any further inference fail loudly; a row selection must
    # resolve the focus id from cached state only -- never re-run the model (R4.1, R8.2).
    predictor = manager.get("mock")

    def _boom(**kwargs):
        raise AssertionError("table.select must not re-run inference")

    monkeypatch.setattr(predictor, "predict_for_demo", _boom)
    monkeypatch.setattr(predictor, "predict_with_trace", _boom)

    target = demo.explanations[1]
    cid = app.on_candidate_select(SimpleNamespace(row_value=_row_for(app, target.entity)), demo)
    assert cid == target.entity_id


def test_demo_exposes_iframe_focus_bridge(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    demo = app.create_demo(manager)
    elem_ids = {getattr(b, "elem_id", None) for b in demo.blocks.values()}
    # The reasoning view has the elem_id the table.select postMessage bridge targets.
    assert "reasoning_view" in elem_ids


def test_rank_button_disabled_when_no_model(monkeypatch):
    app = _fresh_app(monkeypatch)
    manager = PredictorManager(device="cpu", specs=(MOCK_SPEC,))  # no checkpoint -> unavailable
    demo = app.create_demo(manager)
    button = next(b for b in demo.blocks.values() if getattr(b, "value", None) == "Rank candidates")
    assert button.interactive is False  # ranking disabled rather than failing silently (R7.1)


def test_rank_candidates_reports_unknown_entity_with_suggestions(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    monkeypatch.setattr(app, "MANAGER", _mock_manager(tmp_path, monkeypatch))
    # "gen" is not an exact entity but is a substring of gen1/gen2/... so suggestions exist.
    rows, status, graph_html, demo = _last(app.rank_candidates("mock", "gen", "inverse:disease_gene", 5, False, True))
    # Failure reported with suggestions; stale visualization cleared (R7.2).
    assert rows == [] and graph_html == "" and demo is None
    assert "suggest" in status.lower() or "try one of" in status.lower()
    assert "gen1" in status  # a concrete suggested entity is offered


def test_rank_candidates_clears_visualization_when_no_candidates(tmp_path, monkeypatch):
    from biodirfuse.case_study.inference import DemoInferenceResult
    from biodirfuse.case_study.trace import InferenceTrace

    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "MANAGER", manager)
    predictor = manager.get("mock")
    empty = DemoInferenceResult(
        predictions=[], render_trace=InferenceTrace("q", "r", 0, [], []), layer_summaries=[], explanations=[]
    )
    monkeypatch.setattr(predictor, "predict_for_demo", lambda **kwargs: empty)

    rows, status, graph_html, demo = _last(app.rank_candidates("mock", "gen1", "inverse:disease_gene", 5, False, True))
    # No candidates -> table, graph, and state are all cleared (R7.3).
    assert rows == [] and graph_html == "" and demo is None
    assert "no candidates" in status.lower()


def test_demo_uses_tabs_for_table_and_reasoning(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    demo = app.create_demo(manager)
    type_names = {type(block).__name__ for block in demo.blocks.values()}

    # Table and reasoning live in tabs, viewed one at a time at full width.
    assert "Tabs" in type_names or "TabItem" in type_names
    # Both views remain present.
    assert "Dataframe" in type_names and "HTML" in type_names


def test_demo_provides_onboarding_guidance(tmp_path, monkeypatch):
    app = _fresh_app(monkeypatch)
    manager = _mock_manager(tmp_path, monkeypatch)
    demo = app.create_demo(manager)
    texts = " ".join(t for t in (getattr(b, "value", None) for b in demo.blocks.values()) if isinstance(t, str)).lower()

    # Enough guidance to run a query and read the result without external docs (R6.1, R6.2).
    assert "pick a dataset" in texts
    assert "rank candidates" in texts
    assert "select" in texts and "reasoning" in texts  # how to inspect a candidate's path
