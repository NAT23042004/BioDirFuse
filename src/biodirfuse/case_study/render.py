"""Render an :class:`InferenceTrace` as an interactive, animated subgraph.

The output is a single ``<iframe srcdoc=...>`` string suitable for a Gradio
``gr.HTML`` component. It uses vis-network (loaded from a CDN) and ships its own
Play / layer-stepper controls so the user can watch the model's message-passing
frontier grow one propagation layer at a time -- entirely client-side, so there
is no Gradio<->JS state to synchronize.

We wrap everything in an iframe because browsers do not execute ``<script>``
tags injected into the page via innerHTML (which is how ``gr.HTML`` renders),
whereas an iframe ``srcdoc`` document runs normally.
"""

from __future__ import annotations

import html
import json
from typing import TYPE_CHECKING, Sequence

from .trace import InferenceTrace, LayerSummary

if TYPE_CHECKING:
    from .explain import CandidateExplanation

# Colour-blind-friendly palette keyed by biomedical entity type.
TYPE_COLORS = {
    "gene": "#59A14F",
    "disease": "#E15759",
    "drug": "#4E79A7",
    "other": "#B07AA1",
}
QUERY_COLOR = "#F28E2B"
QUERY_BORDER = "#B45F04"
CANDIDATE_BORDER = "#222222"


def _node_payload(trace: InferenceTrace) -> list[dict]:
    scores = [n.score for n in trace.nodes if n.score is not None]
    lo, hi = (min(scores), max(scores)) if scores else (0.0, 1.0)
    span = (hi - lo) or 1.0

    payload = []
    for node in trace.nodes:
        base = 14 + (28 * ((node.score - lo) / span) if node.score is not None else 8)
        size = 38 if node.is_query else (max(base, 22) if node.is_candidate else base)
        label = node.name
        if node.is_candidate and node.rank is not None:
            label = f"#{node.rank} {node.name}"
        title = f"{node.name} | type: {node.type} | first seen at layer {node.first_layer}"
        if node.score is not None:
            title += f" | score: {node.score:.6f}"
        payload.append(
            {
                "id": node.entity_id,
                "label": label,
                "title": title,
                "level": node.first_layer,
                "layer": node.first_layer,
                "shape": "star" if node.is_candidate else "dot",
                "size": size,
                "color": {
                    "background": QUERY_COLOR if node.is_query else TYPE_COLORS.get(node.type, TYPE_COLORS["other"]),
                    "border": QUERY_BORDER if node.is_query else (CANDIDATE_BORDER if node.is_candidate else "#888"),
                },
                "borderWidth": 4 if (node.is_query or node.is_candidate) else 1,
            }
        )
    return payload


# Edge attention is encoded as width + opacity (a relative, per-subgraph scale);
# the raw alpha is always shown numerically so the encoding never misrepresents it.
EDGE_WIDTH_MIN, EDGE_WIDTH_MAX = 1.5, 8.0
EDGE_OPACITY_MIN, EDGE_OPACITY_MAX = 0.35, 1.0
EDGE_COLOR = "#5276A6"  # single hue; prominence comes from width/opacity, not colour
EDGE_COLOR_MISSING = "#bbbbbb"


def _rgba(hex_color: str, opacity: float) -> str:
    """``#rrggbb`` + opacity -> ``rgba(r, g, b, a)`` for CSS gradients."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{opacity})"


def _edge_payload(trace: InferenceTrace) -> list[dict]:
    attentions = [edge.attention for edge in trace.edges if edge.attention is not None]
    lo, hi = (min(attentions), max(attentions)) if attentions else (0.0, 1.0)
    span = (hi - lo) or 1.0

    payload = []
    for index, edge in enumerate(trace.edges):
        if edge.attention is None:
            # No captured weight: render distinctly (thin, dashed, neutral) and do
            # not fabricate a value in the label.
            payload.append(
                {
                    "id": f"e{index}",
                    "from": edge.source,
                    "to": edge.target,
                    "label": edge.relation,
                    "title": f"{edge.relation} | attention: n/a",
                    "layer": edge.layer,
                    "arrows": "to",
                    "dashes": True,
                    "width": 1.0,
                    "font": {"size": 10, "align": "middle"},
                    "color": {"color": EDGE_COLOR_MISSING, "highlight": "#555555", "opacity": 0.5},
                }
            )
            continue
        norm = (edge.attention - lo) / span
        width = EDGE_WIDTH_MIN + norm * (EDGE_WIDTH_MAX - EDGE_WIDTH_MIN)
        opacity = EDGE_OPACITY_MIN + norm * (EDGE_OPACITY_MAX - EDGE_OPACITY_MIN)
        payload.append(
            {
                "id": f"e{index}",
                "from": edge.source,
                "to": edge.target,
                "label": f"{edge.relation} (α={edge.attention:.2f})",
                "title": f"{edge.relation} | attention α={edge.attention:.3f}",
                "layer": edge.layer,
                "arrows": "to",
                "dashes": False,
                "width": round(width, 2),
                "font": {"size": 10, "align": "middle"},
                "color": {"color": EDGE_COLOR, "highlight": "#1f3b66", "opacity": round(opacity, 3)},
            }
        )
    return payload


def _summaries_payload(layer_summaries: Sequence[LayerSummary] | None) -> list[dict]:
    """JSON-ready per-layer narration; empty when none supplied.

    Should be computed on the FULL (pre-prune) trace by the caller so the
    narration reflects what the model expanded, not the trimmed drawing.
    """
    return [
        {
            "layer": s.layer,
            "entered": list(s.entered),
            "edge_count": s.edge_count,
            "frontier_size": s.frontier_size,
        }
        for s in (layer_summaries or [])
    ]


def _legend_items() -> str:
    """Legend HTML: entity types, node roles, and the attention gradient."""
    type_items = "".join(
        f'<span class="lg"><i style="background:{color}"></i>{name}</span>'
        for name, color in (
            ("gene", TYPE_COLORS["gene"]),
            ("disease", TYPE_COLORS["disease"]),
            ("drug", TYPE_COLORS["drug"]),
        )
    )
    role_items = (
        f'<span class="lg"><i style="background:{QUERY_COLOR}"></i>query</span>'
        '<span class="lg"><b>&#9733;</b>candidate</span>'
        '<span class="lg"><b>&#8226;</b>intermediate</span>'
    )
    attention_item = (
        '<span class="lg"><i class="grad" style="background:linear-gradient(90deg,'
        f'{_rgba(EDGE_COLOR, EDGE_OPACITY_MIN)},{_rgba(EDGE_COLOR, EDGE_OPACITY_MAX)})"></i>'
        "attention &alpha; low&rarr;high</span>"
    )
    return type_items + role_items + attention_item


def _dropped_note(trace: InferenceTrace) -> str:
    if not trace.dropped_nodes:
        return ""
    return f" &middot; {trace.dropped_nodes} less-relevant nodes hidden for readability"


def _explanations_payload(explanations: Sequence[CandidateExplanation]) -> list[dict]:
    """JSON-ready per-candidate explanations for client-side highlight + panel."""
    payload = []
    for e in explanations:
        payload.append(
            {
                "entity_id": e.entity_id,
                "rank": e.rank,
                "display_name": e.display_name,
                "score": e.score,
                "known_positive": e.known_positive,
                "literature_supported": e.literature_supported,
                "evidence_association": e.evidence_association,
                "evidence_pmids": list(e.evidence_pmids),
                "reached_by": e.reached_by,
                "path": [
                    {
                        "source_id": h.source_id,
                        "source_name": h.source_name,
                        "relation": h.relation,
                        "target_id": h.target_id,
                        "target_name": h.target_name,
                        "attention": h.attention,
                    }
                    for h in e.path
                ],
                "top_hop": (
                    None
                    if e.top_hop is None
                    else {
                        "source_name": e.top_hop.source_name,
                        "relation": e.top_hop.relation,
                        "target_name": e.top_hop.target_name,
                        "attention": e.top_hop.attention,
                    }
                ),
            }
        )
    return payload


def _base_document(
    *,
    nodes_json: str,
    edges_json: str,
    summaries_json: str,
    number_of_layers: int,
    dropped_note: str,
    height: int,
    selector_html: str = "",
    panel_html: str = "",
    panel_css: str = "",
    extra_js: str = "",
) -> str:
    """Assemble the self-contained iframe document shared by both render entrypoints."""
    legend_items = _legend_items()
    inner = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<style>
  /* Force a light theme inside the iframe so the graph never inherits the page's dark mode. */
  html, body {{ margin:0; background:#ffffff; color:#222; font-family: system-ui, sans-serif; }}
  #bar {{ padding:8px 10px; background:#f7f7f7; border-bottom:1px solid #e2e2e2; display:flex;
          align-items:center; gap:10px; flex-wrap:wrap; }}
  #net {{ width:100%; height:{height - 96}px; background:#ffffff; }}
  button {{ cursor:pointer; padding:4px 12px; border:1px solid #ccc; border-radius:6px; background:#fff; }}
  select {{ padding:4px 6px; border:1px solid #ccc; border-radius:6px; background:#fff; font-size:13px; }}
  #status {{ font-size:13px; color:#333; }}
  .legend {{ font-size:12px; color:#444; margin-left:auto; display:flex; gap:12px; flex-wrap:wrap; }}
  .lg {{ display:inline-flex; align-items:center; gap:4px; }}
  .lg i {{ width:11px; height:11px; border-radius:50%; display:inline-block; }}
  .lg i.grad {{ width:36px; height:9px; border-radius:2px; }}
  .lg b {{ font-size:14px; line-height:1; color:#333; }}
  input[type=range] {{ width:160px; }}
  {panel_css}
</style></head>
<body>
  <div id="bar">
    <button id="play">&#9654; Play</button>
    <button id="step">Step &#9656;</button>
    <input type="range" id="slider" min="0" max="{number_of_layers}" value="{number_of_layers}" step="1">
    {selector_html}
    <span id="status"></span>
    <span class="legend">{legend_items}</span>
  </div>
  <div id="net"></div>
  {panel_html}
<script>
  const allNodes = {nodes_json};
  const allEdges = {edges_json};
  const layerSummaries = {summaries_json};
  const maxLayer = {number_of_layers};
  const nodes = new vis.DataSet(allNodes);
  const edges = new vis.DataSet(allEdges);
  const container = document.getElementById('net');
  const network = new vis.Network(container, {{nodes: nodes, edges: edges}}, {{
    layout: {{ improvedLayout: true, hierarchical: {{ enabled: true, direction: 'LR', sortMethod: 'directed',
               levelSeparation: 220, nodeSpacing: 130, treeSpacing: 200, blockShifting: true }} }},
    physics: false,
    interaction: {{ hover: true, tooltipDelay: 100, zoomView: true, dragView: true, dragNodes: true }},
    nodes: {{ font: {{ size: 14, color: '#222', strokeWidth: 3, strokeColor: '#ffffff' }}, borderWidthSelected: 4 }},
    edges: {{ color: {{ inherit: false }}, smooth: {{ type: 'cubicBezier', forceDirection: 'horizontal', roundness: 0.45 }} }}
  }});
  // Frame the whole subgraph once it is laid out, so it is readable without manual zooming.
  network.once('afterDrawing', () => network.fit({{ animation: false }}));

  function narrate(L, shown) {{
    // Per-step description from the (pre-prune) layer summaries when available.
    const base = (L === 0)
      ? 'Layer 0 / ' + maxLayer + ' — query entity (seed)'
      : 'Propagation layer ' + L + ' / ' + maxLayer + ' — ' + shown + ' entities reached';
    const s = layerSummaries[L];
    if (!s || L === 0) return base + (L === 0 ? '' : '{dropped_note}');
    const names = s.entered.slice(0, 4).join(', ')
      + (s.entered.length > 4 ? ' +' + (s.entered.length - 4) + ' more' : '');
    const entered = s.entered.length + (names ? ' (' + names + ')' : '');
    return base + ' \\u00b7 entered ' + entered + ', ' + s.edge_count + ' edges traversed{dropped_note}';
  }}

  let current = maxLayer;
  function showUpTo(L) {{
    current = L;
    nodes.update(allNodes.map(n => ({{id: n.id, hidden: n.layer > L}})));
    edges.update(allEdges.map(e => ({{id: e.id, hidden: e.layer > L}})));
    const shown = allNodes.filter(n => n.layer <= L).length;
    document.getElementById('slider').value = L;
    document.getElementById('status').textContent = narrate(L, shown);
  }}

  document.getElementById('slider').addEventListener('input', e => showUpTo(parseInt(e.target.value)));
  document.getElementById('step').addEventListener('click', () => showUpTo(current >= maxLayer ? 0 : current + 1));
  let timer = null;
  document.getElementById('play').addEventListener('click', function() {{
    if (timer) {{ clearInterval(timer); timer = null; this.innerHTML = '&#9654; Play'; return; }}
    this.innerHTML = '&#10073;&#10073; Pause';
    showUpTo(0);
    const btn = this;
    timer = setInterval(() => {{
      if (current >= maxLayer) {{ clearInterval(timer); timer = null; btn.innerHTML = '&#9654; Play'; }}
      else showUpTo(current + 1);
    }}, 1100);
  }});

  showUpTo(maxLayer);
  {extra_js}
</script>
</body></html>"""

    return (
        f'<iframe srcdoc="{html.escape(inner, quote=True)}" '
        f'style="width:100%;height:{height}px;border:1px solid #e2e2e2;border-radius:8px;"></iframe>'
    )


def render_trace_html(
    trace: InferenceTrace,
    *,
    layer_summaries: Sequence[LayerSummary] | None = None,
    height: int = 600,
) -> str:
    """Return an iframe HTML string animating the message-passing subgraph.

    When ``layer_summaries`` is supplied, the player's status line narrates each
    propagation step (which entities entered the frontier and how many edges were
    traversed). Pass summaries computed on the full pre-prune trace.
    """
    return _base_document(
        nodes_json=json.dumps(_node_payload(trace)),
        edges_json=json.dumps(_edge_payload(trace)),
        summaries_json=json.dumps(_summaries_payload(layer_summaries)),
        number_of_layers=trace.number_of_layers,
        dropped_note=_dropped_note(trace),
        height=height,
    )


def render_inference_html(
    render_trace: InferenceTrace,
    explanations: Sequence[CandidateExplanation],
    layer_summaries: Sequence[LayerSummary],
    *,
    initial_candidate_id: int | None = None,
    height: int = 620,
) -> str:
    """Return the interactive inference iframe: animation + candidate selector + panel.

    ``render_trace`` is the pruned subgraph for drawing; ``layer_summaries`` and
    ``explanations`` come from the full (pre-prune) graph. Selecting a candidate in
    the in-iframe dropdown highlights its reasoning path and renders an
    explainability summary entirely client-side. CP-fallback candidates and hops
    pruned from the drawing are reported explicitly rather than fabricated.
    """
    options = "".join(
        f'<option value="{e.entity_id}">#{e.rank} {html.escape(e.display_name)}</option>' for e in explanations
    )
    selector_html = f'<select id="candidate" title="Inspect a candidate\'s reasoning path">{options}</select>'
    panel_html = '<div id="panel"></div>'
    panel_css = (
        "#panel { padding:8px 12px; font-size:13px; color:#222; line-height:1.5; "
        "border-top:1px solid #e2e2e2; background:#fcfcfc; }"
    )
    if initial_candidate_id is None:
        # Default to the highest-ranked candidate that actually has a traversed path, so the
        # view opens on one clean highlighted reasoning chain instead of the full candidate cloud.
        with_path = next((e for e in explanations if e.reached_by == "message-passing" and e.path), None)
        chosen = with_path or (explanations[0] if explanations else None)
        initial_candidate_id = chosen.entity_id if chosen is not None else None

    explanations_json = json.dumps(_explanations_payload(explanations))
    initial_json = json.dumps(initial_candidate_id)

    extra_js = f"""
  const explanations = {explanations_json};
  const initialCandidate = {initial_json};
  const nodeIds = new Set(allNodes.map(n => n.id));
  const explById = {{}};
  explanations.forEach(e => {{ explById[e.entity_id] = e; }});

  function alphaText(a) {{ return (a === null || a === undefined) ? '' : ' (\\u03b1=' + a.toFixed(2) + ')'; }}
  function hopText(h) {{
    const shown = (nodeIds.has(h.source_id) && nodeIds.has(h.target_id)) ? '' : ' [not shown in graph]';
    return h.source_name + ' \\u2014(' + h.relation + alphaText(h.attention) + ')\\u2192 ' + h.target_name + shown;
  }}
  function describe(e) {{
    if (!e) return '';
    let s = '<b>#' + e.rank + ' ' + e.display_name + '</b> \\u00b7 score ' + e.score.toFixed(6);
    if (e.known_positive) s += ' \\u00b7 <i>known positive (masked during scoring)</i>';
    s += '<br>';
    if (e.reached_by === 'cp-fallback') {{
      s += 'CP-semantic match (no traversed path).';
    }} else if (e.reached_by === 'query') {{
      s += 'This is the query entity.';
    }} else {{
      if (e.top_hop) {{
        s += 'Strongest link: ' + e.top_hop.source_name + ' \\u2014(' + e.top_hop.relation
           + alphaText(e.top_hop.attention) + ')\\u2192 ' + e.top_hop.target_name + '<br>';
      }}
      s += 'Path: ' + e.path.map(hopText).join('  ');
    }}
    s += '<br>Evidence (offline curated): ' + (e.literature_supported
        ? (e.evidence_association || 'curated (association unspecified)')
          + (e.evidence_pmids.length ? ' \\u2014 PMIDs ' + e.evidence_pmids.join(', ') : '')
        : 'novel hypothesis') + '.';
    return s;
  }}
  function focus(id) {{
    const e = explById[id];
    showUpTo(maxLayer);
    const pathNodes = new Set();
    const pathPairs = new Set();
    if (e) {{ e.path.forEach(h => {{ pathNodes.add(h.source_id); pathNodes.add(h.target_id);
              pathPairs.add(h.source_id + '->' + h.target_id); }}); }}
    const hasPath = pathNodes.size > 0;
    nodes.update(allNodes.map(n => ({{id: n.id, opacity: (!hasPath || pathNodes.has(n.id)) ? 1 : 0.25}})));
    edges.update(allEdges.map(ed => ({{id: ed.id, color: Object.assign({{}}, ed.color,
        {{opacity: (!hasPath || pathPairs.has(ed.from + '->' + ed.to)) ? (ed.color.opacity || 1) : 0.08}})}})));
    document.getElementById('panel').innerHTML = describe(e);
    const sel = document.getElementById('candidate'); if (sel) sel.value = String(id);
  }}
  // The dropdown is the single source of truth for the selected candidate.
  document.getElementById('candidate').addEventListener('change', ev => focus(parseInt(ev.target.value)));
  // External focus bridge (R4.1): the parent page (e.g. a Gradio table.select) posts
  // {{type:'focusCandidate', id}} to drive the SAME selection path -- no re-render, no re-inference.
  // Fallback: if postMessage bridging is unavailable, the app re-emits this iframe with
  // initial_candidate_id set (a localized server round-trip that changes nothing else).
  window.addEventListener('message', function(ev) {{
    const d = ev.data || {{}};
    if (d.type === 'focusCandidate' && d.id !== undefined && d.id !== null) focus(parseInt(d.id));
  }});
  const initId = (initialCandidate !== null && initialCandidate !== undefined)
      ? initialCandidate : (explanations.length ? explanations[0].entity_id : null);
  if (initId !== null && initId !== undefined) focus(initId);
"""

    return _base_document(
        nodes_json=json.dumps(_node_payload(render_trace)),
        edges_json=json.dumps(_edge_payload(render_trace)),
        summaries_json=json.dumps(_summaries_payload(layer_summaries)),
        number_of_layers=render_trace.number_of_layers,
        dropped_note=_dropped_note(render_trace),
        height=height,
        selector_html=selector_html,
        panel_html=panel_html,
        panel_css=panel_css,
        extra_js=extra_js,
    )
