from __future__ import annotations

import numpy as np

from biodirfuse.case_study import CaseStudyPredictor
from biodirfuse.case_study.render import render_trace_html
from biodirfuse.case_study.trace import (
    InferenceTrace,
    LayerSummary,
    build_trace_graph,
    classify_entity_type,
    extract_reasoning_path,
    prune_trace_graph,
    summarize_layers,
)
from biodirfuse.training.seeding import set_global_seed

CONFIG_PATH = "configs/mock/template.yaml"


def test_classify_entity_type_handles_disgenet_and_mock_schemes():
    assert classify_entity_type("C0003467") == "disease"  # UMLS CUI
    assert classify_entity_type("CIDm00000085") == "drug"  # PubChem CID
    assert classify_entity_type("FGF17") == "gene"  # gene symbol
    assert classify_entity_type("disease1") == "disease"
    assert classify_entity_type("gen1") == "gene"
    assert classify_entity_type("drug2") == "drug"


def test_build_trace_graph_layers_and_query_flag():
    raw_layers = [
        {"edges": np.array([[3, 0, 0]]), "frontier": np.array([3, 0])},  # gen->rel0->disease
        {"edges": np.array([[0, 1, 6]]), "frontier": np.array([0, 6])},  # disease->rel1->drug
    ]
    id_to_entity = {0: "disease1", 3: "gen1", 6: "drug1"}
    id_to_relation = {0: "disease_gene", 1: "gene_drug"}

    trace = build_trace_graph(
        raw_layers,
        query_id=3,
        query_relation="inverse:disease_gene",
        id_to_entity=id_to_entity,
        id_to_relation=id_to_relation,
        candidate_ids={6: (1, 0.9)},
        node_scores={0: 0.5, 3: 0.0, 6: 0.9},
    )

    assert isinstance(trace, InferenceTrace)
    assert trace.number_of_layers == 2
    query = [n for n in trace.nodes if n.is_query]
    assert len(query) == 1 and query[0].name == "gen1" and query[0].first_layer == 0
    candidate = [n for n in trace.nodes if n.is_candidate]
    assert candidate and candidate[0].name == "drug1" and candidate[0].rank == 1
    # the drug is discovered at the second propagation step -> layer 2
    drug = next(n for n in trace.nodes if n.name == "drug1")
    assert drug.first_layer == 2
    assert {e.relation for e in trace.edges} == {"disease_gene", "gene_drug"}


def test_prune_keeps_query_and_candidates_and_counts_drops():
    raw_layers = [
        {"edges": np.array([[0, 0, i] for i in range(1, 30)]), "frontier": np.arange(30)},
    ]
    id_to_entity = {i: f"e{i}" for i in range(30)}
    id_to_relation = {0: "rel"}
    trace = build_trace_graph(
        raw_layers,
        query_id=0,
        query_relation="rel",
        id_to_entity=id_to_entity,
        id_to_relation=id_to_relation,
        candidate_ids={29: (1, 5.0)},
        node_scores={i: float(i) for i in range(30)},
    )

    pruned = prune_trace_graph(trace, max_nodes_per_layer=5)

    names = {n.name for n in pruned.nodes}
    assert "e0" in names  # query kept
    assert "e29" in names  # candidate kept even though not in the per-layer top
    assert pruned.dropped_nodes > 0
    assert len(pruned.nodes) < len(trace.nodes)
    # every surviving edge connects two surviving nodes
    surviving = {n.entity_id for n in pruned.nodes}
    assert all(e.source in surviving and e.target in surviving for e in pruned.edges)


def test_predict_with_trace_does_not_perturb_forward_and_returns_graph():
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")
    kwargs = dict(entity="gen1", relation="inverse:disease_gene", top_k=5, hide_known_positives=False)

    # The model's edge sampling (gumbel_softmax) is stochastic, so two forward
    # passes differ unless the RNG is reset. Seeding identically isolates the
    # trace's effect: if tracing is pure observation, results are identical.
    set_global_seed(7)
    baseline = predictor.predict(**kwargs)
    set_global_seed(7)
    traced, graph = predictor.predict_with_trace(**kwargs)

    assert [p.as_dict() for p in baseline] == [p.as_dict() for p in traced]
    assert isinstance(graph, InferenceTrace)
    assert graph.number_of_layers >= 1
    assert any(n.is_query and n.name == "gen1" for n in graph.nodes)
    assert any(n.is_candidate for n in graph.nodes)
    # candidate nodes in the graph correspond to the returned ranked predictions
    candidate_names = {n.name for n in graph.nodes if n.is_candidate}
    assert candidate_names == {p.entity for p in traced}


def test_render_trace_html_is_self_contained_iframe():
    trace = InferenceTrace(
        query_entity="gen1",
        query_relation="inverse:disease_gene",
        number_of_layers=2,
        nodes=[],
        edges=[],
    )
    # build a tiny real graph
    import numpy as np

    trace = build_trace_graph(
        [{"edges": np.array([[3, 0, 0]]), "frontier": np.array([3, 0])}],
        query_id=3,
        query_relation="inverse:disease_gene",
        id_to_entity={0: "disease1", 3: "gen1"},
        id_to_relation={0: "disease_gene"},
        candidate_ids={0: (1, 0.9)},
        node_scores={0: 0.9, 3: 0.0},
    )
    html_str = render_trace_html(trace)

    assert html_str.startswith("<iframe")
    assert "vis-network" in html_str  # CDN library referenced
    assert "srcdoc=" in html_str  # scripts run inside the iframe document
    assert "Play" in html_str  # animation control present


def test_build_trace_graph_attaches_per_edge_attention():
    raw_layers = [
        {
            "edges": np.array([[3, 0, 0], [3, 0, 5]]),
            "attention": np.array([0.92, 0.08]),
            "frontier": np.array([3, 0, 5]),
        }
    ]
    trace = build_trace_graph(
        raw_layers,
        query_id=3,
        query_relation="rel0",
        id_to_entity={0: "disease0", 3: "gen3", 5: "gen5"},
        id_to_relation={0: "rel0"},
        candidate_ids={0: (1, 2.0)},
    )
    by_target = {e.target: e.attention for e in trace.edges}
    assert by_target[0] == 0.92
    assert by_target[5] == 0.08


def test_build_trace_graph_attention_optional():
    # Records without an "attention" key must still work (attention=None).
    raw_layers = [{"edges": np.array([[3, 0, 0]]), "frontier": np.array([3, 0])}]
    trace = build_trace_graph(
        raw_layers,
        query_id=3,
        query_relation="rel0",
        id_to_entity={0: "d0", 3: "g3"},
        id_to_relation={0: "rel0"},
    )
    assert all(e.attention is None for e in trace.edges)


def test_extract_reasoning_path_prefers_high_attention():
    # query 3 -> {0 (0.9), 7 (0.2)} ; then 0 -> 6 (0.8). Candidate 6 reached via 3->0->6.
    raw_layers = [
        {"edges": np.array([[3, 0, 0], [3, 0, 7]]), "attention": np.array([0.9, 0.2]), "frontier": np.array([3, 0, 7])},
        {"edges": np.array([[0, 1, 6]]), "attention": np.array([0.8]), "frontier": np.array([0, 6])},
    ]
    trace = build_trace_graph(
        raw_layers,
        query_id=3,
        query_relation="rel0",
        id_to_entity={0: "d0", 3: "g3", 6: "drug6", 7: "g7"},
        id_to_relation={0: "rel0", 1: "rel1"},
        candidate_ids={6: (1, 3.0)},
    )
    path = extract_reasoning_path(trace, candidate_id=6)
    assert path is not None
    assert [(e.source, e.target) for e in path] == [(3, 0), (0, 6)]
    assert path[0].attention == 0.9 and path[1].attention == 0.8


def test_extract_reasoning_path_none_for_cp_fallback_candidate():
    # Candidate 99 is flagged (CP fallback) but never reached by any edge.
    raw_layers = [{"edges": np.array([[3, 0, 0]]), "attention": np.array([0.5]), "frontier": np.array([3, 0])}]
    trace = build_trace_graph(
        raw_layers,
        query_id=3,
        query_relation="rel0",
        id_to_entity={0: "d0", 3: "g3", 99: "drug99"},
        id_to_relation={0: "rel0"},
        candidate_ids={99: (1, 1.0)},
    )
    assert extract_reasoning_path(trace, candidate_id=99) is None


def test_summarize_layers_reports_per_layer_entry_and_edges():
    # query 3 -> {0, 7} at layer 1 (two edges); then 0 -> 6 at layer 2 (one edge).
    raw_layers = [
        {"edges": np.array([[3, 0, 0], [3, 0, 7]]), "attention": np.array([0.9, 0.2]), "frontier": np.array([3, 0, 7])},
        {"edges": np.array([[0, 1, 6]]), "attention": np.array([0.8]), "frontier": np.array([0, 6])},
    ]
    trace = build_trace_graph(
        raw_layers,
        query_id=3,
        query_relation="rel0",
        id_to_entity={0: "d0", 3: "g3", 6: "drug6", 7: "g7"},
        id_to_relation={0: "rel0", 1: "rel1"},
        candidate_ids={6: (1, 3.0)},
    )

    summaries = summarize_layers(trace)

    assert [s.layer for s in summaries] == [0, 1, 2]  # one entry per slider position incl. query seed
    assert all(isinstance(s, LayerSummary) for s in summaries)

    # Layer 0: query only, no edges traversed yet.
    assert summaries[0].entered == ("g3",)
    assert summaries[0].entered_ids == (3,)
    assert summaries[0].edge_count == 0
    assert summaries[0].frontier_size == 1

    # Layer 1: two entities first reached via two edges.
    assert set(summaries[1].entered) == {"d0", "g7"}
    assert set(summaries[1].entered_ids) == {0, 7}
    assert summaries[1].edge_count == 2
    assert summaries[1].frontier_size == 3  # cumulative: query + 2

    # Layer 2: the candidate enters via one edge.
    assert summaries[2].entered == ("drug6",)
    assert summaries[2].entered_ids == (6,)
    assert summaries[2].edge_count == 1
    assert summaries[2].frontier_size == 4


def test_summarize_layers_handles_empty_trace():
    trace = InferenceTrace(query_entity="g3", query_relation="rel0", number_of_layers=0, nodes=[], edges=[])
    summaries = summarize_layers(trace)
    assert [s.layer for s in summaries] == [0]
    assert summaries[0].entered == () and summaries[0].edge_count == 0 and summaries[0].frontier_size == 0


def test_predict_with_trace_edges_carry_attention():
    set_global_seed(0)
    predictor = CaseStudyPredictor.from_artifacts(config_path=CONFIG_PATH, device="cpu")
    entity = predictor.entity_names[0]
    relation = predictor.relation_labels[0]
    _preds, trace = predictor.predict_with_trace(entity=entity, relation=relation, top_k=3)
    assert trace.edges, "expected a non-empty message-passing subgraph"
    assert any(e.attention is not None for e in trace.edges)
    assert all(e.attention is None or 0.0 <= e.attention <= 1.0 for e in trace.edges)
