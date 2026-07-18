"""Turn a raw GNN message-passing trace into a visualizable subgraph.

The BioDirFuse model expands an active node frontier layer-by-layer during
its forward pass (see ``GNNModel.forward``). When the model is run with a
``trace`` list, each propagation step appends a small record of the edges it
expanded and the entities that survived Top-K sampling. This module converts
that raw, id-based trace into a typed, layered graph (:class:`InferenceTrace`)
that the Gradio app renders as an animated subgraph.

Nothing here touches the model or its numerics -- it is pure post-processing of
data the forward pass already produced.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

# --- node typing --------------------------------------------------------------

def classify_entity_type(name: str) -> str:
    """Best-effort biomedical type of an entity from its identifier string.

    Handles both the DisGeNet identifier scheme (UMLS CUIs for diseases,
    PubChem ``CID...`` for drugs/chemicals, gene symbols otherwise) and the
    ``data/mock`` toy naming (``disease*`` / ``gen*`` / ``drug*``). The type only
    drives node colour in the UI, so an imperfect guess is acceptable.
    """
    lowered = name.lower()
    if name.startswith(("CIDm", "CIDs")) or lowered.startswith(("drug", "chem")):
        return "drug"
    # UMLS CUI: 'C' followed by digits (e.g. C0003467); mock 'disease1'.
    if lowered.startswith("disease") or (len(name) > 1 and name[0] in "Cc" and name[1:].isdigit()):
        return "disease"
    if lowered.startswith(("gen", "pathway")):
        return "gene" if lowered.startswith("gen") else "other"
    return "gene"


# --- data model ---------------------------------------------------------------

@dataclass
class TraceNode:
    entity_id: int
    name: str
    type: str
    first_layer: int
    is_query: bool = False
    is_candidate: bool = False
    rank: int | None = None
    score: float | None = None


@dataclass
class TraceEdge:
    source: int
    target: int
    relation: str
    layer: int
    attention: float | None = None


@dataclass
class InferenceTrace:
    query_entity: str
    query_relation: str
    number_of_layers: int
    nodes: list[TraceNode] = field(default_factory=list)
    edges: list[TraceEdge] = field(default_factory=list)
    dropped_nodes: int = 0

    @property
    def layers(self) -> int:
        return self.number_of_layers


@dataclass(frozen=True)
class LayerSummary:
    """Human-readable narration of one propagation depth.

    ``layer`` 0 is the query seed; ``1..number_of_layers`` are the message-passing
    rings. ``entered`` are the entities *first reached* at this layer, ``edge_count``
    the edges traversed at this layer, and ``frontier_size`` the cumulative number
    of entities reached up to and including it.
    """

    layer: int
    entered: tuple[str, ...]
    entered_ids: tuple[int, ...]
    edge_count: int
    frontier_size: int


# --- builder ------------------------------------------------------------------

def build_trace_graph(
    raw_layers: Sequence[Mapping[str, np.ndarray]],
    *,
    query_id: int,
    query_relation: str,
    id_to_entity: Mapping[int, str],
    id_to_relation: Mapping[int, str],
    candidate_ids: Mapping[int, tuple[int, float]] | None = None,
    node_scores: Mapping[int, float] | None = None,
) -> InferenceTrace:
    """Assemble an :class:`InferenceTrace` from per-layer forward records.

    ``raw_layers`` is the list appended by ``GNNModel.forward(trace=...)``. Each
    item has ``edges`` of shape ``(E, 3)`` (head, relation, tail ids) and
    ``frontier`` of shape ``(N,)`` (surviving entity ids). Layer numbering puts
    the query at layer 0; tails discovered in propagation step ``s`` (0-indexed)
    appear at layer ``s + 1`` so the UI can reveal the graph one ring at a time.

    ``candidate_ids`` maps entity_id -> (rank, score) for the ranked top-K so
    those nodes are flagged; ``node_scores`` supplies the model's blended score
    for every visited entity (used for node sizing and pruning).
    """
    number_of_layers = len(raw_layers)
    candidate_ids = candidate_ids or {}
    node_scores = node_scores or {}

    nodes: dict[int, TraceNode] = {}

    def ensure_node(entity_id: int, first_layer: int) -> TraceNode:
        node = nodes.get(entity_id)
        if node is None:
            name = id_to_entity.get(entity_id, str(entity_id))
            node = TraceNode(
                entity_id=entity_id,
                name=name,
                type=classify_entity_type(name),
                first_layer=first_layer,
                score=node_scores.get(entity_id),
            )
            nodes[entity_id] = node
        elif first_layer < node.first_layer:
            node.first_layer = first_layer
        return node

    # The query is the seed of the whole expansion.
    ensure_node(query_id, 0).is_query = True

    edges: list[TraceEdge] = []
    edge_by_key: dict[tuple[int, int, int, int], TraceEdge] = {}
    for step, record in enumerate(raw_layers):
        reveal_layer = step + 1
        triples = np.asarray(record["edges"]).reshape(-1, 3)
        attention = record.get("attention")
        attention = np.asarray(attention).reshape(-1) if attention is not None else None
        for j, (head, relation, tail) in enumerate(triples.tolist()):
            head, relation, tail = int(head), int(relation), int(tail)
            ensure_node(head, step)
            ensure_node(tail, reveal_layer)
            a = float(attention[j]) if attention is not None and j < len(attention) else None
            key = (head, tail, relation, reveal_layer)
            existing = edge_by_key.get(key)
            if existing is not None:
                # keep the strongest attention seen for a repeated edge
                if a is not None and (existing.attention is None or a > existing.attention):
                    existing.attention = a
                continue
            edge = TraceEdge(
                source=head,
                target=tail,
                relation=id_to_relation.get(relation, str(relation)),
                layer=reveal_layer,
                attention=a,
            )
            edge_by_key[key] = edge
            edges.append(edge)

    # Flag ranked candidates. Some top-K answers come from the CP fallback and
    # were never visited by message passing; surface them as final-layer nodes
    # so the user can see which predictions the subgraph actually reached.
    for entity_id, (rank, score) in candidate_ids.items():
        node = ensure_node(entity_id, number_of_layers)
        node.is_candidate = True
        node.rank = rank
        node.score = score

    return InferenceTrace(
        query_entity=id_to_entity.get(query_id, str(query_id)),
        query_relation=query_relation,
        number_of_layers=number_of_layers,
        nodes=list(nodes.values()),
        edges=edges,
    )


# --- narration ----------------------------------------------------------------

def summarize_layers(trace: InferenceTrace) -> list[LayerSummary]:
    """Per-layer narration of the message-passing expansion.

    Returns one :class:`LayerSummary` per slider position (``0..number_of_layers``):
    which entities first entered the frontier at that layer, how many edges were
    traversed at that layer, and the cumulative frontier size. Pure post-processing
    of an :class:`InferenceTrace`. Intended to run on the **full (pre-prune)** trace
    so the narration reflects what the model actually expanded, not the trimmed
    drawing; entities entering each layer keep the trace's insertion order.
    """
    entered_by_layer: dict[int, list[TraceNode]] = defaultdict(list)
    for node in trace.nodes:
        entered_by_layer[node.first_layer].append(node)

    edge_count_by_layer: dict[int, int] = defaultdict(int)
    for edge in trace.edges:
        edge_count_by_layer[edge.layer] += 1

    summaries: list[LayerSummary] = []
    cumulative = 0
    for layer in range(trace.number_of_layers + 1):
        entered = entered_by_layer.get(layer, [])
        cumulative += len(entered)
        summaries.append(
            LayerSummary(
                layer=layer,
                entered=tuple(node.name for node in entered),
                entered_ids=tuple(node.entity_id for node in entered),
                edge_count=edge_count_by_layer.get(layer, 0),
                frontier_size=cumulative,
            )
        )
    return summaries


# --- pruning ------------------------------------------------------------------

def prune_trace_graph(trace: InferenceTrace, *, max_nodes_per_layer: int = 12) -> InferenceTrace:
    """Reduce a dense trace to a readable subgraph.

    Deep layers can reach 40+ entities; drawing all of them is unreadable. This
    function decides what survives -- the readability-vs-faithfulness trade-off
    at the heart of the visualization.

    Invariants any policy must preserve:
      * the query node is always kept,
      * every ranked candidate node is always kept,
      * an edge is kept only if BOTH endpoints survive,
      * ``dropped_nodes`` records how many were removed (no silent truncation).

    TODO(user-contribution): implement the policy for the remaining
    intermediate frontier nodes. The baseline below keeps, per layer, the
    ``max_nodes_per_layer`` nodes with the largest blended score. Consider
    instead: keeping nodes on shortest paths between the query and candidates,
    capping by node degree, or a hybrid. Edit the marked block.
    """
    must_keep = {n.entity_id for n in trace.nodes if n.is_query or n.is_candidate}

    # ----- begin policy block (customize me) -----------------------------------
    by_layer: dict[int, list[TraceNode]] = defaultdict(list)
    for node in trace.nodes:
        if node.entity_id not in must_keep:
            by_layer[node.first_layer].append(node)

    keep_ids = set(must_keep)
    for layer_nodes in by_layer.values():
        ranked = sorted(layer_nodes, key=lambda n: (n.score is not None, n.score or 0.0), reverse=True)
        keep_ids.update(n.entity_id for n in ranked[:max_nodes_per_layer])
    # ----- end policy block ----------------------------------------------------

    kept_nodes = [n for n in trace.nodes if n.entity_id in keep_ids]
    kept_edges = [e for e in trace.edges if e.source in keep_ids and e.target in keep_ids]

    return InferenceTrace(
        query_entity=trace.query_entity,
        query_relation=trace.query_relation,
        number_of_layers=trace.number_of_layers,
        nodes=kept_nodes,
        edges=kept_edges,
        dropped_nodes=len(trace.nodes) - len(kept_nodes),
    )


# --- reasoning path -----------------------------------------------------------

def extract_reasoning_path(
    trace: InferenceTrace, candidate_id: int, *, max_hops: int = 6
) -> list[TraceEdge] | None:
    """Extract a query->candidate reasoning path along highest-attention edges.

    Returns the ordered list of :class:`TraceEdge` hops from the query node to
    ``candidate_id``, choosing the shortest path and, among edges at each step,
    preferring the one with the largest attention weight. Returns an empty list
    if the candidate *is* the query, and ``None`` if the candidate was never
    reached by message passing (e.g. a CP-fallback prediction) -- callers should
    then report a "CP-semantic match (no traversed path)".
    """
    query_id = next((n.entity_id for n in trace.nodes if n.is_query), None)
    if query_id is None:
        return None
    if candidate_id == query_id:
        return []

    adjacency: dict[int, list[TraceEdge]] = defaultdict(list)
    for edge in trace.edges:
        adjacency[edge.source].append(edge)

    parent: dict[int, TraceEdge] = {}
    visited = {query_id}
    queue = deque([(query_id, 0)])
    found = False
    while queue and not found:
        node, depth = queue.popleft()
        if depth >= max_hops:
            continue
        # explore stronger-attention edges first so ties resolve toward the
        # path the model actually weighted most heavily
        outgoing = sorted(
            adjacency.get(node, []),
            key=lambda e: (e.attention is not None, e.attention or 0.0),
            reverse=True,
        )
        for edge in outgoing:
            if edge.target in visited:
                continue
            visited.add(edge.target)
            parent[edge.target] = edge
            if edge.target == candidate_id:
                found = True
                break
            queue.append((edge.target, depth + 1))

    if not found:
        return None

    path: list[TraceEdge] = []
    cursor = candidate_id
    while cursor != query_id:
        edge = parent[cursor]
        path.append(edge)
        cursor = edge.source
    path.reverse()
    return path
