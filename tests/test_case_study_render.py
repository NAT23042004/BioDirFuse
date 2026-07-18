from __future__ import annotations

import html

import numpy as np

from biodirfuse.case_study.explain import build_explanations
from biodirfuse.case_study.inference import CandidatePrediction
from biodirfuse.case_study.render import _edge_payload, render_inference_html, render_trace_html
from biodirfuse.case_study.trace import build_trace_graph, prune_trace_graph, summarize_layers


def _trace_with_mixed_attention():
    # Three edges from the query: alpha 0.9, 0.1, and (missing) None.
    # build_trace_graph assigns attention[j] per edge, or None when j >= len(attention).
    raw_layers = [
        {
            "edges": np.array([[3, 0, 0], [3, 0, 5], [3, 0, 8]]),
            "attention": np.array([0.9, 0.1]),  # third edge has no attention -> None
            "frontier": np.array([3, 0, 5, 8]),
        }
    ]
    return build_trace_graph(
        raw_layers,
        query_id=3,
        query_relation="rel0",
        id_to_entity={0: "d0", 3: "g3", 5: "g5", 8: "g8"},
        id_to_relation={0: "rel0"},
        candidate_ids={0: (1, 0.9)},
    )


def test_edge_payload_encodes_attention_as_width_and_opacity():
    trace = _trace_with_mixed_attention()
    payload = _edge_payload(trace)
    by_target = {e["to"]: e for e in payload}

    strong, weak = by_target[0], by_target[5]  # alpha 0.9 vs 0.1
    # Higher attention is perceptibly more prominent (R2.1).
    assert strong["width"] > weak["width"]
    assert strong["color"]["opacity"] > weak["color"]["opacity"]
    # Edges keep their direction.
    assert strong["arrows"] == "to" and weak["arrows"] == "to"


def test_edge_payload_shows_raw_attention_in_label_and_title():
    trace = _trace_with_mixed_attention()
    by_target = {e["to"]: e for e in _edge_payload(trace)}

    strong = by_target[0]
    # Raw alpha shown numerically so the visual encoding never misrepresents it (R2.2, R8.3).
    assert "0.90" in strong["label"]
    assert "rel0" in strong["label"]
    assert "0.9" in strong["title"]


def test_edge_payload_missing_attention_is_dashed_and_not_fabricated():
    trace = _trace_with_mixed_attention()
    by_target = {e["to"]: e for e in _edge_payload(trace)}

    missing = by_target[8]  # the edge with attention=None
    assert missing["dashes"] is True
    # No fabricated alpha value in the label (R8.4).
    assert "α" not in missing["label"] and "=" not in missing["label"]
    assert missing["label"] == "rel0"


def _two_layer_trace():
    raw_layers = [
        {"edges": np.array([[3, 0, 0], [3, 0, 7]]), "attention": np.array([0.9, 0.2]), "frontier": np.array([3, 0, 7])},
        {"edges": np.array([[0, 1, 6]]), "attention": np.array([0.8]), "frontier": np.array([0, 6])},
    ]
    return build_trace_graph(
        raw_layers,
        query_id=3,
        query_relation="rel0",
        id_to_entity={0: "d0", 3: "g3", 6: "drug6", 7: "g7"},
        id_to_relation={0: "rel0", 1: "rel1"},
        candidate_ids={6: (1, 3.0)},
    )


def test_render_html_embeds_layer_summaries_for_per_step_narration():
    trace = _two_layer_trace()
    summaries = summarize_layers(trace)

    html_str = render_trace_html(trace, layer_summaries=summaries)

    # The narration data is embedded and the status builder describes each step (R3.3).
    assert "layerSummaries" in html_str
    assert "traversed" in html_str.lower()
    # Entities that entered a layer are available to the narration (e.g. d0, g7 at layer 1).
    assert "d0" in html_str and "g7" in html_str


def test_render_html_without_summaries_still_renders_and_is_backward_compatible():
    trace = _two_layer_trace()
    html_str = render_trace_html(trace)  # no layer_summaries passed

    assert html_str.startswith("<iframe")
    assert "layerSummaries" in html_str  # const always present (empty array when none)
    assert "Play" in html_str


def test_render_html_legend_explains_attention_roles_and_types():
    trace = _trace_with_mixed_attention()
    html_str = render_trace_html(trace)

    lowered = html_str.lower()
    # Legend covers attention strength, node roles, and entity types (R2.3, R2.4).
    assert "attention" in lowered
    assert "query" in lowered and "candidate" in lowered
    assert "gene" in lowered and "disease" in lowered and "drug" in lowered


def _inference_inputs():
    # Candidate 6 reached by message passing; candidate 99 only by CP fallback.
    trace = build_trace_graph(
        [
            {
                "edges": np.array([[3, 0, 0], [3, 0, 7]]),
                "attention": np.array([0.9, 0.2]),
                "frontier": np.array([3, 0, 7]),
            },
            {"edges": np.array([[0, 1, 6]]), "attention": np.array([0.8]), "frontier": np.array([0, 6])},
        ],
        query_id=3,
        query_relation="rel0",
        id_to_entity={0: "d0", 3: "g3", 6: "drug6", 7: "g7", 99: "drug99"},
        id_to_relation={0: "rel0", 1: "rel1"},
        candidate_ids={6: (1, 3.0), 99: (2, 1.0)},
    )
    preds = [
        CandidatePrediction(
            rank=1,
            entity_id=6,
            entity="drug6",
            score=3.0,
            known_positive=True,
            pubmed_query="q6",
            entity_name="Drug Six",
            literature_supported=True,
            evidence_pmids=("111",),
        ),
        CandidatePrediction(rank=2, entity_id=99, entity="drug99", score=1.0, known_positive=False, pubmed_query="q99"),
    ]
    return trace, build_explanations(preds, trace), summarize_layers(trace)


def test_render_inference_html_has_selector_and_panel():
    trace, explanations, summaries = _inference_inputs()
    html_str = render_inference_html(trace, explanations, summaries)
    doc = html.unescape(html_str)  # the iframe srcdoc content is HTML-escaped

    assert html_str.startswith("<iframe")
    assert 'id="candidate"' in doc  # in-iframe candidate selector (R1.1)
    assert 'id="panel"' in doc  # explainability panel (R5.1)
    assert "Drug Six" in doc and "drug99" in doc  # ranked candidate options
    assert "explanations" in doc  # per-candidate data embedded for client-side highlight


def test_render_inference_html_handles_evidence_and_cp_fallback_copy():
    trace, explanations, summaries = _inference_inputs()
    html_str = render_inference_html(trace, explanations, summaries)

    # Offline-evidence labelling + CP-fallback wording + masked-known-positive flag.
    assert "offline curated" in html_str.lower()
    assert "CP-semantic match (no traversed path)" in html_str
    assert "masked during scoring" in html_str.lower()


def test_render_inference_html_reuses_attention_and_narration():
    trace, explanations, summaries = _inference_inputs()
    html_str = render_inference_html(trace, explanations, summaries)

    lowered = html_str.lower()
    assert "traversed" in lowered  # per-step narration (R3.3)
    assert "attention" in lowered  # legend / encoding (R2.3)
    # Raw alpha appears on edge labels; json.dumps renders α as the \\u03b1 escape.
    assert "\\u03b1=" in html_str  # raw alpha on edges (R2.2)


def test_render_inference_html_panel_shows_curated_association():
    trace, _explanations, summaries = _inference_inputs()
    pred = CandidatePrediction(
        rank=1,
        entity_id=6,
        entity="drug6",
        score=3.0,
        known_positive=False,
        pubmed_query="q",
        entity_name="Drug Six",
        literature_supported=True,
        evidence_pmids=("777",),
        evidence_association="not associated",
    )
    explanations = build_explanations([pred], trace)
    html_str = render_inference_html(trace, explanations, summaries)

    # The panel surfaces the real curated association (incl. negatives), embedded for the JS.
    assert "not associated" in html_str
    # The misleading generic label is gone.
    assert "literature-supported" not in html_str


def test_render_inference_html_defaults_focus_to_candidate_with_path():
    # rank #1 (drug99) is CP-fallback (never reached); rank #2 (drug6) is message-passing.
    trace = build_trace_graph(
        [{"edges": np.array([[3, 0, 6]]), "attention": np.array([0.8]), "frontier": np.array([3, 6])}],
        query_id=3,
        query_relation="rel0",
        id_to_entity={3: "g3", 6: "drug6", 99: "drug99"},
        id_to_relation={0: "rel0"},
        candidate_ids={99: (1, 2.0), 6: (2, 1.0)},
    )
    preds = [
        CandidatePrediction(rank=1, entity_id=99, entity="drug99", score=2.0, known_positive=False, pubmed_query="q"),
        CandidatePrediction(rank=2, entity_id=6, entity="drug6", score=1.0, known_positive=False, pubmed_query="q"),
    ]
    explanations = build_explanations(preds, trace)
    html_str = render_inference_html(trace, explanations, summarize_layers(trace))

    # Default focus is the top candidate that HAS a path (drug6, id 6), not the CP-fallback #1.
    assert "initialCandidate = 6" in html_str


def test_render_inference_html_preselects_initial_candidate():
    trace, explanations, summaries = _inference_inputs()
    html_str = render_inference_html(trace, explanations, summaries, initial_candidate_id=99)

    assert "initialCandidate = 99" in html_str


def test_render_inference_html_discloses_pruning():
    # A dense layer forces prune_trace_graph to drop nodes; the drawing must say so (R7.4).
    big = build_trace_graph(
        [{"edges": np.array([[0, 0, i] for i in range(1, 30)]), "frontier": np.arange(30)}],
        query_id=0,
        query_relation="rel",
        id_to_entity={i: f"e{i}" for i in range(30)},
        id_to_relation={0: "rel"},
        candidate_ids={29: (1, 5.0)},
        node_scores={i: float(i) for i in range(30)},
    )
    pruned = prune_trace_graph(big, max_nodes_per_layer=5)
    assert pruned.dropped_nodes > 0

    html_str = render_inference_html(pruned, [], summarize_layers(big))
    assert "hidden for readability" in html_str  # pruning disclosed, no silent truncation


def test_render_inference_html_listens_for_external_focus_messages():
    trace, explanations, summaries = _inference_inputs()
    html_str = render_inference_html(trace, explanations, summaries)
    doc = html.unescape(html_str)  # srcdoc content is HTML-escaped (single quotes -> &#x27;)

    # External focus bridge: the parent posts {type:"focusCandidate", id} into the iframe (R4.1).
    assert "addEventListener('message'" in doc
    assert "focusCandidate" in doc
    # The bridge routes into the SAME selection path as the dropdown (no re-render).
    assert "focus(parseInt(d.id))" in doc
