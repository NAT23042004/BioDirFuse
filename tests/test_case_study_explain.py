from __future__ import annotations

import numpy as np

from biodirfuse.case_study.explain import CandidateExplanation, PathHop, build_explanations
from biodirfuse.case_study.inference import CandidatePrediction
from biodirfuse.case_study.trace import build_trace_graph


def _trace():
    # query g3 -> {d0 (0.9), g7 (0.2)} at layer 1 ; d0 -> drug6 (0.8) at layer 2.
    # drug99 is flagged as a candidate but never reached by any edge (CP fallback).
    raw_layers = [
        {"edges": np.array([[3, 0, 0], [3, 0, 7]]), "attention": np.array([0.9, 0.2]), "frontier": np.array([3, 0, 7])},
        {"edges": np.array([[0, 1, 6]]), "attention": np.array([0.8]), "frontier": np.array([0, 6])},
    ]
    return build_trace_graph(
        raw_layers,
        query_id=3,
        query_relation="rel0",
        id_to_entity={0: "d0", 3: "g3", 6: "drug6", 7: "g7", 99: "drug99"},
        id_to_relation={0: "rel0", 1: "rel1"},
        candidate_ids={6: (1, 3.0), 99: (2, 1.0)},
    )


def test_build_explanations_message_passing_candidate_has_full_path_and_top_hop():
    trace = _trace()
    pred = CandidatePrediction(
        rank=1,
        entity_id=6,
        entity="drug6",
        score=3.0,
        known_positive=False,
        pubmed_query="q6",
        entity_name="Drug Six",
        literature_supported=True,
        evidence_pmids=("111", "222"),
    )

    [exp] = build_explanations([pred], trace)

    assert isinstance(exp, CandidateExplanation)
    assert exp.reached_by == "message-passing"
    assert exp.display_name == "Drug Six"  # uses entity_name when present
    assert exp.literature_supported is True and exp.evidence_pmids == ("111", "222")
    assert exp.pubmed_query == "q6" and exp.score == 3.0 and exp.known_positive is False

    assert all(isinstance(h, PathHop) for h in exp.path)
    assert [(h.source_id, h.target_id) for h in exp.path] == [(3, 0), (0, 6)]
    assert (exp.path[0].source_name, exp.path[0].target_name) == ("g3", "d0")
    assert exp.path[1].relation == "rel1" and exp.path[1].attention == 0.8
    # top_hop is the highest-attention hop on the path
    assert exp.top_hop is not None and exp.top_hop.attention == 0.9 and exp.top_hop.source_id == 3


def test_build_explanations_carries_curated_association():
    trace = _trace()
    pred = CandidatePrediction(
        rank=1,
        entity_id=6,
        entity="drug6",
        score=3.0,
        known_positive=False,
        pubmed_query="q",
        literature_supported=True,
        evidence_pmids=("1",),
        evidence_association="ambiguous",
    )
    [exp] = build_explanations([pred], trace)
    assert exp.evidence_association == "ambiguous"


def test_build_explanations_cp_fallback_candidate_has_no_path():
    trace = _trace()
    pred = CandidatePrediction(
        rank=2,
        entity_id=99,
        entity="drug99",
        score=1.0,
        known_positive=True,
        pubmed_query="q99",
    )

    [exp] = build_explanations([pred], trace)

    assert exp.reached_by == "cp-fallback"
    assert exp.path == ()
    assert exp.top_hop is None
    assert exp.display_name == "drug99"  # falls back to entity id-string when no curated name
    assert exp.known_positive is True


def test_build_explanations_query_equals_candidate():
    trace = _trace()
    pred = CandidatePrediction(
        rank=1,
        entity_id=3,
        entity="g3",
        score=9.0,
        known_positive=False,
        pubmed_query="q3",
    )

    [exp] = build_explanations([pred], trace)

    assert exp.reached_by == "query"
    assert exp.path == () and exp.top_hop is None


def test_build_explanations_preserves_order_and_does_not_refabricate():
    trace = _trace()
    preds = [
        CandidatePrediction(rank=1, entity_id=6, entity="drug6", score=3.0, known_positive=False, pubmed_query="q6"),
        CandidatePrediction(rank=2, entity_id=99, entity="drug99", score=1.0, known_positive=False, pubmed_query="q99"),
    ]

    exps = build_explanations(preds, trace)

    assert [e.rank for e in exps] == [1, 2]  # input order preserved, no reordering (8.2)
    assert [e.entity_id for e in exps] == [6, 99]


def test_top_hop_none_when_path_has_no_attention():
    # A path whose edges carry no attention must not fabricate a "strongest" hop.
    raw_layers = [{"edges": np.array([[3, 0, 6]]), "frontier": np.array([3, 6])}]  # no "attention" key
    trace = build_trace_graph(
        raw_layers,
        query_id=3,
        query_relation="rel0",
        id_to_entity={3: "g3", 6: "drug6"},
        id_to_relation={0: "rel0"},
        candidate_ids={6: (1, 2.0)},
    )
    pred = CandidatePrediction(rank=1, entity_id=6, entity="drug6", score=2.0, known_positive=False, pubmed_query="q")

    [exp] = build_explanations([pred], trace)

    assert exp.reached_by == "message-passing"
    assert len(exp.path) == 1 and exp.path[0].attention is None
    assert exp.top_hop is None  # cannot rank hops by attention → none claimed
