"""Assemble render-ready, faithful explanations for ranked candidates.

This is pure post-processing of one forward pass: it joins each
:class:`~biodirfuse.case_study.inference.CandidatePrediction` with its query→candidate
reasoning path (extracted from the **full**, pre-prune trace) and the offline
evidence already attached to the prediction. It never re-scores or reorders the
predictions (R8.2), and it represents absence explicitly -- a candidate reached
only by the CP semantic fallback has no path (not a fabricated one), and a hop
without a captured attention weight keeps ``attention=None`` (R8.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from .inference import CandidatePrediction
from .trace import InferenceTrace, extract_reasoning_path

ReachedBy = Literal["message-passing", "cp-fallback", "query"]


@dataclass(frozen=True)
class PathHop:
    """One hop of a query→candidate reasoning path."""

    source_id: int
    source_name: str
    relation: str
    target_id: int
    target_name: str
    attention: float | None  # raw DQAP alpha; None when not captured


@dataclass(frozen=True)
class CandidateExplanation:
    """A ranked candidate plus the faithful story of how it was reached."""

    rank: int
    entity_id: int
    entity: str
    display_name: str
    score: float
    known_positive: bool
    literature_supported: bool
    evidence_association: str | None
    evidence_pmids: tuple[str, ...]
    pubmed_query: str
    reached_by: ReachedBy
    path: tuple[PathHop, ...]
    top_hop: PathHop | None


def build_explanations(
    predictions: Sequence[CandidatePrediction],
    trace: InferenceTrace,
) -> list[CandidateExplanation]:
    """Build one :class:`CandidateExplanation` per prediction, in input order.

    ``trace`` should be the FULL (pre-prune) graph so paths are complete even when
    an intermediate hop would be pruned from the drawing. Predictions are neither
    reordered nor re-weighted.
    """
    id_to_name = {node.entity_id: node.name for node in trace.nodes}

    explanations: list[CandidateExplanation] = []
    for prediction in predictions:
        raw_path = extract_reasoning_path(trace, prediction.entity_id)
        if raw_path is None:
            reached_by: ReachedBy = "cp-fallback"
            hops: tuple[PathHop, ...] = ()
        elif len(raw_path) == 0:
            reached_by = "query"
            hops = ()
        else:
            reached_by = "message-passing"
            hops = tuple(
                PathHop(
                    source_id=edge.source,
                    source_name=id_to_name.get(edge.source, str(edge.source)),
                    relation=edge.relation,
                    target_id=edge.target,
                    target_name=id_to_name.get(edge.target, str(edge.target)),
                    attention=edge.attention,
                )
                for edge in raw_path
            )

        explanations.append(
            CandidateExplanation(
                rank=prediction.rank,
                entity_id=prediction.entity_id,
                entity=prediction.entity,
                display_name=prediction.entity_name or prediction.entity,
                score=prediction.score,
                known_positive=prediction.known_positive,
                literature_supported=prediction.literature_supported,
                evidence_association=prediction.evidence_association,
                evidence_pmids=prediction.evidence_pmids,
                pubmed_query=prediction.pubmed_query,
                reached_by=reached_by,
                path=hops,
                top_hop=_top_hop(hops),
            )
        )
    return explanations


def _top_hop(hops: tuple[PathHop, ...]) -> PathHop | None:
    """The highest-attention hop, or ``None`` if no hop carries an attention weight.

    Returning ``None`` rather than an arbitrary hop avoids implying a "strongest"
    edge the model never quantified (R8.4).
    """
    scored = [hop for hop in hops if hop.attention is not None]
    if not scored:
        return None
    return max(scored, key=lambda hop: hop.attention)
