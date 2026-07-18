from __future__ import annotations

import os
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Load a local .env (e.g. CASE_STUDY_*_CHECKPOINT / _CONFIG) so the demo can be
# configured by file instead of inline env vars. Existing environment variables win
# (override=False), and the load is skipped under pytest so tests control the env.
if "PYTEST_CURRENT_TEST" not in os.environ:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

from biodirfuse.case_study.datasets import PredictorManager  # noqa: E402
from biodirfuse.case_study.render import render_inference_html  # noqa: E402
from biodirfuse.training.seeding import set_global_seed  # noqa: E402

MANAGER = PredictorManager()

# The case-study forward pass samples edges stochastically; seed each query so the
# same inputs always give the same ranking. That makes toggling a filter change only
# the affected rows, rather than reshuffling everything from fresh sampling.
DEMO_SEED = 0

RESULT_HEADERS = ["rank", "candidate", "name", "score", "known_positive", "evidence", "pmids"]
RESULT_DATATYPES = ["number", "str", "str", "str", "str", "str", "str"]


def _evidence_label(prediction) -> str:
    """Faithful curated-evidence label.

    Shows the actual curated association ("associated" / "ambiguous" /
    "not associated") for pairs present in the PharmGKB table — including negative
    or ambiguous findings — rather than collapsing them to a generic "supported".
    Pairs absent from the table are a "novel hypothesis".
    """
    if not prediction.literature_supported:
        return "novel hypothesis"
    return prediction.evidence_association or "curated (association unspecified)"


def _row(prediction):
    pmids = ", ".join(prediction.evidence_pmids) if prediction.evidence_pmids else "—"
    return [
        prediction.rank,
        prediction.entity,
        prediction.entity_name or prediction.entity,
        f"{prediction.score:.8f}",
        "yes" if prediction.known_positive else "no",
        _evidence_label(prediction),
        pmids,
    ]


def _format_rows(predictions):
    return [_row(prediction) for prediction in predictions]


def _ranking_note(hide_known_positives, hide_query_entity) -> str:
    """Describe which entities were excluded from the ranking (so the top-K is meaningful)."""
    excluded = []
    if hide_known_positives:
        excluded.append("known positives")
    if hide_query_entity:
        excluded.append("the query entity")
    return f"Excluded from ranking: {', '.join(excluded)}." if excluded else "Ranking over all candidates."


def _dataset_choices(manager: PredictorManager):
    return [(spec.label, spec.key) for spec in manager.available_datasets()]


# Preferred default dataset for the demo: shallower traces + literature evidence read cleaner.
_PREFERRED_DEFAULT_DATASET = "pharmgkb"


def _default_dataset_key(choices):
    keys = [key for _, key in choices]
    if _PREFERRED_DEFAULT_DATASET in keys:
        return _PREFERRED_DEFAULT_DATASET
    return keys[0] if keys else None


def _relation_and_entity(predictor):
    labels = predictor.relation_labels
    sample = predictor.entity_names[0] if predictor.entity_names else ""
    return labels, (labels[0] if labels else None), sample


def on_dataset_change(dataset_key):
    predictor, error = MANAGER.try_get(dataset_key) if dataset_key else (None, "No dataset selected.")
    if predictor is None:
        return (
            gr.update(choices=[], value=None),  # relation
            gr.update(placeholder=""),  # entity
            [],  # results (cleared)
            "",  # reasoning_graph (cleared)
            error,  # load_status_md (the dataset banner)
            gr.update(interactive=False),  # predict_button
            "",  # prediction_status (clear stale query result)
        )
    labels, first, sample = _relation_and_entity(predictor)
    status = (
        f"Loaded **{dataset_key}** — {predictor.data_loader.number_of_entities} entities, "
        f"{len(labels)} query relations."
    )
    return (
        gr.update(choices=labels, value=first),
        gr.update(placeholder=f"e.g. {sample}" if sample else ""),
        [],
        "",
        status,  # load_status_md (the dataset banner) — updates on every switch
        gr.update(interactive=True),
        "",  # prediction_status (clear stale query result)
    )


def _candidate_id_for_row(row_value, demo_result):
    """Entity id for a selected table row, matched by candidate name.

    Matching by the candidate value (not the row index) keeps selection correct even
    when rows are hidden by the display filter. Returns None for a no-op.
    """
    if demo_result is None or not row_value:
        return None
    candidate_col = RESULT_HEADERS.index("candidate")
    if len(row_value) <= candidate_col:
        return None
    entity = row_value[candidate_col]
    for explanation in demo_result.explanations:
        if explanation.entity == entity:
            return explanation.entity_id
    return None


def on_candidate_select(evt: gr.SelectData, demo_result):
    """Map a ranked-candidates table selection to its candidate id.

    Uses the selected row's candidate value (robust to filtered/hidden rows) to find
    the matching explanation, returning its entity id for the iframe focus bridge, or
    a no-op update when no ranking has run. Never re-runs inference (R4.1, R8.2).
    """
    candidate_id = _candidate_id_for_row(getattr(evt, "row_value", None), demo_result)
    return candidate_id if candidate_id is not None else gr.update()


def on_filter_change(demo_result, dataset_key, entity, relation, top_k, hide_known_positives, hide_query_entity=True):
    """Checkbox handler that works whether or not 'Rank candidates' was clicked.

    If a ranking is cached, re-rank it from the cached forward pass (masking changes the
    top-K, and the graph/explanations are rebuilt) — instantly, with no model re-run.
    Otherwise run a full ranking first using the current inputs.
    """
    if demo_result is not None and getattr(demo_result, "forward", None) is not None:
        predictor, error = MANAGER.try_get(dataset_key) if dataset_key else (None, "No dataset selected.")
        if predictor is None:
            yield [], error or "The configured model is unavailable.", gr.update(), demo_result
            return
        result = predictor.rerank_for_demo(
            demo_result.forward,
            top_k=int(top_k),
            hide_known_positives=hide_known_positives,
            hide_query_entity=hide_query_entity,
        )
        if not result.predictions:
            yield [], "No candidates remain after filtering.", gr.update(), result
            return
        graph_html = render_inference_html(result.render_trace, result.explanations, result.layer_summaries)
        yield (
            _format_rows(result.predictions),
            f"Re-ranked top {len(result.predictions)}. "
            f"{_ranking_note(hide_known_positives, hide_query_entity)} (no model re-run)",
            graph_html,
            result,
        )
        return
    yield from rank_candidates(dataset_key, entity, relation, top_k, hide_known_positives, hide_query_entity)


# Forwards a candidate id into the live reasoning iframe (paired with the iframe's
# message listener). No re-render, no re-inference -- the same path as the in-iframe dropdown.
_FOCUS_BRIDGE_JS = """(cid) => {
  if (cid === null || cid === undefined) return;
  const frame = document.querySelector('#reasoning_view iframe');
  if (frame && frame.contentWindow) {
    frame.contentWindow.postMessage({type: 'focusCandidate', id: cid}, '*');
  }
}"""


def rank_candidates(dataset_key, entity, relation, top_k, hide_known_positives, hide_query_entity=True, progress=None):
    """Generator: stream (rows, status, graph_html, demo_result) for the selected dataset.

    Calls predict_for_demo once so the ranking, the visualized subgraph, the
    per-step narration and the per-candidate explanations all come from the same
    forward pass. The 4th value (a DemoInferenceResult, or None) is held in
    gr.State so table selections can focus the graph without re-running inference.
    """
    progress = progress or gr.Progress()
    predictor, error = MANAGER.try_get(dataset_key) if dataset_key else (None, "No dataset selected.")
    if predictor is None:
        yield [], error or "The configured model is unavailable.", "", None
        return

    if not (entity or "").strip():
        # Reached when a control (e.g. a filter checkbox) changes before a query is set.
        yield [], "Enter an input entity, then press **Rank candidates**.", "", None
        return

    progress(0.1, desc="Resolving entity")
    yield [], "⏳ Running BioDirFuse message passing…", "", None

    try:
        progress(0.45, desc="GNN propagation")
        set_global_seed(DEMO_SEED)  # deterministic per query, so the ranking is stable
        # The filters mask before top-K, so the table shows the most likely *novel*
        # candidates. The forward pass is cached so toggling re-ranks without re-running it.
        result = predictor.predict_for_demo(
            entity=entity,
            relation=relation,
            top_k=int(top_k),
            hide_known_positives=hide_known_positives,
            hide_query_entity=hide_query_entity,
        )
    except Exception as exc:
        suggestions = predictor.suggest_entities(entity)
        suggestion_text = f" Suggested entities: {', '.join(suggestions)}." if suggestions else ""
        yield [], f"Prediction failed: {exc}.{suggestion_text}", "", None
        return

    if not result.predictions:
        yield [], "No candidates remain after filtering.", "", None
        return

    progress(0.85, desc="Building reasoning graph")
    graph_html = render_inference_html(result.render_trace, result.explanations, result.layer_summaries)
    progress(1.0, desc="Done")
    yield (
        _format_rows(result.predictions),
        f"Ran query: `{entity.strip()}` + `{relation}` on `{dataset_key}`. "
        f"Returned {len(result.predictions)} candidates across {result.render_trace.number_of_layers} "
        f"propagation layers. {_ranking_note(hide_known_positives, hide_query_entity)} "
        f"No PubMed lookup was performed.",
        graph_html,
        result,
    )


def create_demo(manager: PredictorManager) -> gr.Blocks:
    choices = _dataset_choices(manager)
    default_key = _default_dataset_key(choices)

    predictor = None
    load_status = "No dataset checkpoints are configured for this Space."
    if default_key:
        predictor, error = manager.try_get(default_key)
        if predictor is not None:
            load_status = (
                f"Loaded **{default_key}** — {predictor.data_loader.number_of_entities} entities, "
                f"{len(predictor.relation_labels)} query relations."
            )
        else:
            load_status = error or "The configured model is unavailable."

    if predictor is not None:
        relation_labels, first_relation, sample_entity = _relation_and_entity(predictor)
    else:
        relation_labels, first_relation, sample_entity = [], None, ""
    model_available = predictor is not None

    with gr.Blocks(title="BioDirFuse Case Study Candidate Explorer") as blocks:
        gr.Markdown("# BioDirFuse Case Study Candidate Explorer")
        gr.Markdown(
            "### How to use\n"
            "1. **Pick a dataset** from the dropdown.\n"
            "2. **Enter an input entity** and choose a **query relation**.\n"
            "3. Press **Rank candidates**.\n"
            "\n"
            "Then explore the result in two tabs — **Ranked candidates** and **Reasoning (beta)** "
            "(switch between them):\n"
            "- **Select a candidate** (in the table or the graph's dropdown) to highlight the "
            "**attention-weighted reasoning path** that connects it to your query.\n"
            "- Press **▶ Play** to watch the message-passing frontier expand one propagation layer at a time."
        )
        load_status_md = gr.Markdown(load_status)

        with gr.Row():
            dataset = gr.Dropdown(label="Dataset", choices=choices, value=default_key)

        with gr.Row():
            entity = gr.Textbox(label="Input entity", placeholder=f"e.g. {sample_entity}" if sample_entity else "")
            relation = gr.Dropdown(label="Query relation", choices=relation_labels, value=first_relation)
            top_k = gr.Slider(label="Top K", minimum=1, maximum=100, value=10, step=1)

        hide_known_positives = gr.Checkbox(
            label="Hide known positives",
            value=True,
            info="Exclude links already in the training graph from the ranking, so the top "
            "candidates are novel predictions. Re-ranks instantly (no model re-run). "
            "(The query entity is always excluded from its own ranking.)",
        )

        predict_button = gr.Button("Rank candidates", variant="primary", interactive=model_available)
        prediction_status = gr.Markdown()

        # Tabs so each view gets the full width and is read one at a time. Both stay in
        # the DOM, so a table-row selection still focuses the reasoning iframe in its tab.
        with gr.Tabs():
            with gr.Tab("Ranked candidates"):
                gr.Markdown(
                    "Each candidate shows its human-readable name, score, whether it is a known positive, and its "
                    "evidence status. **Evidence is offline curated** (PharmGKB relationships table) — not a live "
                    "PubMed lookup and not a prospective discovery claim. **Select a candidate** to focus it in the "
                    "**Reasoning (beta)** tab."
                )
                results = gr.Dataframe(headers=RESULT_HEADERS, datatype=RESULT_DATATYPES, interactive=False)
            with gr.Tab("Reasoning (beta)"):
                gr.Markdown(
                    "🧪 **Beta** — the reasoning visualization is a work in progress; we're improving its clarity "
                    "and explainability.\n\n"
                    "▶ **Play** replays the inference layer-by-layer; the slider scrubs propagation depth. "
                    "The ⭐ starred nodes are the ranked candidates; the highlighted node is your query entity. "
                    "**Select a candidate** (here or in the table) to highlight its attention-weighted reasoning "
                    "path and read its summary."
                )
                reasoning_graph = gr.HTML(elem_id="reasoning_view")

        # Holds the last DemoInferenceResult so table selections can focus the graph
        # without re-running inference; focus_signal forwards a selected id to the bridge.
        viz_state = gr.State()
        focus_signal = gr.Number(visible=False)

        dataset.change(
            on_dataset_change,
            inputs=[dataset],
            outputs=[relation, entity, results, reasoning_graph, load_status_md, predict_button, prediction_status],
        )
        predict_button.click(
            rank_candidates,
            inputs=[dataset, entity, relation, top_k, hide_known_positives],
            outputs=[results, prediction_status, reasoning_graph, viz_state],
        )
        # Toggling the filter re-ranks the cached forward pass instantly; if no ranking has
        # been run yet, it runs one first (so the filter works before clicking the button).
        hide_known_positives.change(
            on_filter_change,
            inputs=[viz_state, dataset, entity, relation, top_k, hide_known_positives],
            outputs=[results, prediction_status, reasoning_graph, viz_state],
        )
        # Selecting a table row posts a focus message into the live iframe (no re-render,
        # no re-inference). Pairs with the iframe's "focusCandidate" message listener.
        results.select(on_candidate_select, inputs=[viz_state], outputs=[focus_signal]).then(
            None, inputs=[focus_signal], outputs=None, js=_FOCUS_BRIDGE_JS
        )

    return blocks


demo = create_demo(MANAGER)


if __name__ == "__main__":
    demo.launch()
