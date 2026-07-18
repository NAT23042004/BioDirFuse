from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from biodirfuse.case_study.evidence import load_pharmgkb_evidence
from biodirfuse.case_study.trace import (
    InferenceTrace,
    LayerSummary,
    build_trace_graph,
    prune_trace_graph,
    summarize_layers,
)

if TYPE_CHECKING:
    from biodirfuse.case_study.explain import CandidateExplanation
from biodirfuse.config.parser import load_config
from biodirfuse.dataloader import LoaderMode
from biodirfuse.dataloader.base import DataLoader, create_loader
from biodirfuse.models.gnn import GNNModel
from biodirfuse.training.seeding import set_global_seed
from biodirfuse.training.trainer import RESUME_TRAINER_CONFIG_EXCLUDE, Trainer

REQUIRED_CHECKPOINT_KEYS = (
    "model_state_dict",
    "data_loader_state",
    "data_loader_config",
    "model_config",
    "trainer_config",
)


@dataclass(frozen=True)
class RelationOption:
    relation_id: int
    label: str
    relation_name: str
    direction: str
    inverse_of: str | None = None


@dataclass(frozen=True)
class CandidatePrediction:
    rank: int
    entity_id: int
    entity: str
    score: float
    known_positive: bool
    pubmed_query: str
    is_query: bool = False
    entity_name: str | None = None
    literature_supported: bool = False
    evidence_pmids: tuple[str, ...] = ()
    # Curated association label for the pair (e.g. "associated", "ambiguous",
    # "not associated"); None when the pair is absent from the curated table.
    evidence_association: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DemoInferenceResult:
    """Everything the demo UI needs from one forward pass.

    ``render_trace`` is the pruned subgraph for drawing, while ``layer_summaries``
    and ``explanations`` are derived from the **full** (pre-prune) graph so the
    narration and reasoning paths stay faithful to what the model actually
    expanded, even when the drawing is trimmed for legibility.
    """

    predictions: list[CandidatePrediction]
    render_trace: InferenceTrace
    layer_summaries: list[LayerSummary]
    explanations: list[CandidateExplanation]
    # Cached single forward pass, so the demo can re-rank (different masking / top-K)
    # without re-running the model. Opaque to callers; pass back to rerank_for_demo.
    forward: _QueryContext | None = None


@dataclass
class _QueryContext:
    """Internal carrier of one forward pass, reusable across re-rankings.

    Holds the full score vector and message-passing trace so masking + top-K can be
    re-applied cheaply (pure post-processing, no model call).
    """

    subject_id: int
    relation_option: RelationOption
    score_vector: Any
    raw_trace: list | None
    known_positive_ids: frozenset = frozenset()


class CaseStudyPredictor:
    def __init__(
        self,
        *,
        data_loader: DataLoader,
        model: GNNModel,
        device: str,
        config_path: str,
        checkpoint_path: str | None = None,
        checkpoint_warnings: list[str] | None = None,
    ) -> None:
        self.data_loader = data_loader
        self.model = model
        self.device = device
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.checkpoint_warnings = tuple(checkpoint_warnings or [])
        self.model.eval()

        self._entity_lookup = {
            name.casefold(): entity_id for name, entity_id in data_loader.entity_to_id_mapping.items()
        }
        self._relation_options = self._build_relation_options()
        self._relation_lookup = self._build_relation_lookup(self._relation_options)
        # Offline curated names/PMIDs (PharmGKB only; None for datasets without a raw table).
        self.evidence = load_pharmgkb_evidence(self.data_loader.data_path)

    @classmethod
    def from_artifacts(
        cls,
        *,
        config_path: str,
        checkpoint_path: str | None = None,
        device: str = "cpu",
        require_checkpoint: bool = False,
        allow_legacy_without_data_loader_state: bool = False,
    ) -> CaseStudyPredictor:
        config = load_config(config_path)
        config.trainer.device = device
        config.trainer.use_amp = False

        resolved_checkpoint_path = str(Path(checkpoint_path)) if checkpoint_path else None
        if require_checkpoint and not resolved_checkpoint_path:
            raise ValueError("Checkpoint path is required for the case-study demo.")
        checkpoint = None
        checkpoint_warnings = []
        if resolved_checkpoint_path:
            if not Path(resolved_checkpoint_path).exists():
                raise FileNotFoundError(f"Checkpoint not found: {resolved_checkpoint_path}")
            checkpoint = torch.load(resolved_checkpoint_path, map_location=torch.device(device), weights_only=False)
            checkpoint_warnings = cls._validate_checkpoint(
                checkpoint,
                config=config,
                path=resolved_checkpoint_path,
                allow_legacy_without_data_loader_state=allow_legacy_without_data_loader_state,
            )

        seed = (
            int((checkpoint.get("trainer_config") or {}).get("seed", config.trainer.seed))
            if checkpoint
            else config.trainer.seed
        )
        set_global_seed(seed)
        data_loader = create_loader(config.data_loader)
        model = GNNModel(config.model, data_loader).to(device)

        if checkpoint is not None:
            if "data_loader_state" in checkpoint and checkpoint["data_loader_state"] is not None:
                data_loader.load_state_dict(checkpoint["data_loader_state"])
            model.load_state_dict(checkpoint["model_state_dict"])

        return cls(
            data_loader=data_loader,
            model=model,
            device=device,
            config_path=str(config_path),
            checkpoint_path=resolved_checkpoint_path,
            checkpoint_warnings=checkpoint_warnings,
        )

    @staticmethod
    def _validate_checkpoint(
        checkpoint: Any,
        *,
        config: Any,
        path: str,
        allow_legacy_without_data_loader_state: bool = False,
    ) -> list[str]:
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"Checkpoint {path} did not contain a mapping payload.")

        missing = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in checkpoint]
        checkpoint_warnings = []
        missing_data_loader_state = "data_loader_state" in missing
        if allow_legacy_without_data_loader_state and missing_data_loader_state:
            missing.remove("data_loader_state")
            checkpoint_warnings.append(
                "Checkpoint has no data_loader_state; using the deterministic data split from the configured seed."
            )
        if missing:
            raise ValueError(f"Checkpoint {path} is missing required case-study metadata: {missing}.")
        empty_data_loader_state = not missing_data_loader_state and checkpoint["data_loader_state"] is None
        if empty_data_loader_state and not allow_legacy_without_data_loader_state:
            raise ValueError(f"Checkpoint {path} has an empty data_loader_state.")
        if empty_data_loader_state and allow_legacy_without_data_loader_state:
            checkpoint_warnings.append(
                "Checkpoint has an empty data_loader_state; using the deterministic data split from the configured seed."
            )

        current_configs = {
            "data_loader_config": config.data_loader.model_dump(),
            "model_config": config.model.model_dump(),
            "trainer_config": config.trainer.model_dump(),
        }
        mismatches: list[str] = []
        mismatches.extend(
            Trainer._compare_config_dicts(
                current_configs["data_loader_config"],
                checkpoint["data_loader_config"],
                path="data_loader_config",
            )
        )
        mismatches.extend(
            Trainer._compare_config_dicts(
                current_configs["model_config"],
                checkpoint["model_config"],
                path="model_config",
            )
        )
        mismatches.extend(
            Trainer._compare_config_dicts(
                current_configs["trainer_config"],
                checkpoint["trainer_config"],
                path="trainer_config",
                excluded_keys=RESUME_TRAINER_CONFIG_EXCLUDE,
            )
        )
        if mismatches:
            raise ValueError("Checkpoint config is incompatible with the case-study config: " + "; ".join(mismatches))
        return checkpoint_warnings

    @property
    def relation_options(self) -> list[RelationOption]:
        return list(self._relation_options)

    @property
    def relation_labels(self) -> list[str]:
        return [option.label for option in self._relation_options]

    @property
    def entity_names(self) -> list[str]:
        return [
            self.data_loader.id_to_entity_mapping[entity_id] for entity_id in range(self.data_loader.number_of_entities)
        ]

    def suggest_entities(self, query: str, limit: int = 10) -> list[str]:
        query = query.strip().casefold()
        if not query:
            return self.entity_names[:limit]
        return [entity for entity in self.entity_names if query in entity.casefold()][:limit]

    def predict(
        self,
        *,
        entity: str,
        relation: str | int,
        top_k: int = 20,
        hide_known_positives: bool = True,
        hide_query_entity: bool = True,
    ) -> list[CandidatePrediction]:
        predictions, _ = self._run_query(
            entity=entity,
            relation=relation,
            top_k=top_k,
            hide_known_positives=hide_known_positives,
            hide_query_entity=hide_query_entity,
            collect_trace=False,
        )
        return predictions

    def predict_with_trace(
        self,
        *,
        entity: str,
        relation: str | int,
        top_k: int = 20,
        hide_known_positives: bool = True,
        hide_query_entity: bool = True,
        max_nodes_per_layer: int = 12,
    ) -> tuple[list[CandidatePrediction], InferenceTrace]:
        """Rank candidates AND return the model's message-passing subgraph.

        The rankings are identical to :meth:`predict` for the same query; the
        trace is captured by observing the forward pass and does not perturb it.
        """
        predictions, context = self._run_query(
            entity=entity,
            relation=relation,
            top_k=top_k,
            hide_known_positives=hide_known_positives,
            hide_query_entity=hide_query_entity,
            collect_trace=True,
        )
        graph = self._build_full_trace(predictions, context)
        return predictions, prune_trace_graph(graph, max_nodes_per_layer=max_nodes_per_layer)

    def predict_for_demo(
        self,
        *,
        entity: str,
        relation: str | int,
        top_k: int = 20,
        hide_known_positives: bool = True,
        hide_query_entity: bool = True,
        max_nodes_per_layer: int = 12,
    ) -> DemoInferenceResult:
        """Rank candidates and assemble all the demo UI needs from one forward pass.

        Narration (:func:`summarize_layers`) and per-candidate reasoning paths
        (via :func:`build_explanations`) are computed on the **full** graph; only
        ``render_trace`` is pruned. This composes existing post-processing and adds
        no new scoring, so the rankings are identical to :meth:`predict`.
        """
        context = self._forward_context(entity=entity, relation=relation, collect_trace=True)
        return self._assemble_demo(context, top_k, hide_known_positives, hide_query_entity, max_nodes_per_layer)

    def rerank_for_demo(
        self,
        context: _QueryContext,
        *,
        top_k: int = 20,
        hide_known_positives: bool = True,
        hide_query_entity: bool = True,
        max_nodes_per_layer: int = 12,
    ) -> DemoInferenceResult:
        """Re-rank a cached forward pass with new masking / top-K — no model call.

        Lets the demo apply the 'hide known positives' / 'hide query entity' filters
        (which change *which* candidates make the top-K) instantly, since the
        expensive forward pass is reused from a prior :meth:`predict_for_demo`.
        """
        return self._assemble_demo(context, top_k, hide_known_positives, hide_query_entity, max_nodes_per_layer)

    def _assemble_demo(
        self,
        context: _QueryContext,
        top_k: int,
        hide_known_positives: bool,
        hide_query_entity: bool,
        max_nodes_per_layer: int,
    ) -> DemoInferenceResult:
        # Local import avoids an inference <-> explain import cycle at module load.
        from biodirfuse.case_study.explain import build_explanations

        predictions = self._rank_from_context(
            context, top_k=top_k, hide_known_positives=hide_known_positives, hide_query_entity=hide_query_entity
        )
        full_trace = self._build_full_trace(predictions, context)
        return DemoInferenceResult(
            predictions=predictions,
            render_trace=prune_trace_graph(full_trace, max_nodes_per_layer=max_nodes_per_layer),
            layer_summaries=summarize_layers(full_trace),
            explanations=build_explanations(predictions, full_trace),
            forward=context,
        )

    def _build_full_trace(self, predictions: list[CandidatePrediction], context: _QueryContext) -> InferenceTrace:
        """Build the full (un-pruned) message-passing subgraph from a query context."""
        score_vector = context.score_vector
        node_scores = {entity_id: float(score_vector[entity_id]) for entity_id in range(len(score_vector))}
        candidate_ids = {p.entity_id: (p.rank, p.score) for p in predictions}
        return build_trace_graph(
            context.raw_trace or [],
            query_id=context.subject_id,
            query_relation=context.relation_option.label,
            id_to_entity=self.data_loader.id_to_entity_mapping,
            id_to_relation=self.data_loader.id_to_relation_mapping,
            candidate_ids=candidate_ids,
            node_scores=node_scores,
        )

    def _run_query(
        self,
        *,
        entity: str,
        relation: str | int,
        top_k: int,
        hide_known_positives: bool,
        hide_query_entity: bool,
        collect_trace: bool,
    ) -> tuple[list[CandidatePrediction], _QueryContext]:
        context = self._forward_context(entity=entity, relation=relation, collect_trace=collect_trace)
        predictions = self._rank_from_context(
            context,
            top_k=top_k,
            hide_known_positives=hide_known_positives,
            hide_query_entity=hide_query_entity,
        )
        return predictions, context

    def _forward_context(self, *, entity: str, relation: str | int, collect_trace: bool) -> _QueryContext:
        """Run one forward pass and cache its score vector + trace for re-ranking."""
        subject_id = self._resolve_entity(entity)
        relation_option = self._resolve_relation(relation)
        subject = torch.tensor([subject_id], dtype=torch.long, device=self.device)
        relation_tensor = torch.tensor([relation_option.relation_id], dtype=torch.long, device=self.device)

        raw_trace: list | None = [] if collect_trace else None
        with torch.no_grad():
            scores, _ = self.model(subject, relation_tensor, mode=LoaderMode.TEST, trace=raw_trace)

        return _QueryContext(
            subject_id=subject_id,
            relation_option=relation_option,
            score_vector=scores[0].detach().cpu(),
            raw_trace=raw_trace,
            known_positive_ids=frozenset(self._known_positive_ids(subject_id, relation_option.relation_id)),
        )

    def _rank_from_context(
        self, context: _QueryContext, *, top_k: int, hide_known_positives: bool, hide_query_entity: bool
    ) -> list[CandidatePrediction]:
        """Mask + top-K + build predictions from a cached forward pass (no model call)."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        masked_scores = context.score_vector.clone()
        if hide_known_positives:
            for entity_id in context.known_positive_ids:
                masked_scores[entity_id] = float("-inf")
        if hide_query_entity:
            masked_scores[context.subject_id] = float("-inf")

        finite_candidate_ids = torch.isfinite(masked_scores).nonzero(as_tuple=False).flatten()
        if len(finite_candidate_ids) == 0:
            return []

        k = min(top_k, len(finite_candidate_ids))
        values, indices = torch.topk(masked_scores, k=k)
        query_entity = self.data_loader.id_to_entity_mapping[context.subject_id]

        predictions = []
        for rank, (score, candidate_id) in enumerate(zip(values.tolist(), indices.tolist(), strict=True), start=1):
            candidate = self.data_loader.id_to_entity_mapping[int(candidate_id)]
            if self.evidence is not None:
                entity_name = self.evidence.name(candidate)
                literature_supported, evidence_pmids, association = self.evidence.support(query_entity, candidate)
            else:
                entity_name, literature_supported, evidence_pmids, association = None, False, (), None
            predictions.append(
                CandidatePrediction(
                    rank=rank,
                    entity_id=int(candidate_id),
                    entity=candidate,
                    score=float(score),
                    known_positive=int(candidate_id) in context.known_positive_ids,
                    is_query=int(candidate_id) == context.subject_id,
                    pubmed_query=self._pubmed_query(query_entity, context.relation_option, candidate),
                    entity_name=entity_name,
                    literature_supported=literature_supported,
                    evidence_pmids=evidence_pmids,
                    evidence_association=association,
                )
            )
        return predictions

    def _resolve_entity(self, entity: str) -> int:
        entity = entity.strip()
        if entity in self.data_loader.entity_to_id_mapping:
            return int(self.data_loader.entity_to_id_mapping[entity])

        folded = entity.casefold()
        if folded in self._entity_lookup:
            return int(self._entity_lookup[folded])

        suggestions = self.suggest_entities(entity)
        suggestion_text = f" Try one of: {', '.join(suggestions)}." if suggestions else ""
        raise ValueError(f"Unknown entity '{entity}'.{suggestion_text}")

    def _resolve_relation(self, relation: str | int) -> RelationOption:
        if isinstance(relation, int):
            key = str(relation)
        else:
            key = relation.strip()
        if key in self._relation_lookup:
            return self._relation_lookup[key]
        folded = key.casefold()
        if folded in self._relation_lookup:
            return self._relation_lookup[folded]

        available = ", ".join(self.relation_labels[:10])
        raise ValueError(f"Unknown relation '{relation}'. Available relation labels include: {available}")

    def _known_positive_ids(self, subject_id: int, relation_id: int) -> set[int]:
        values = self.data_loader.filters.get((subject_id, relation_id), [])
        return {int(value) for value in values}

    def _build_relation_options(self) -> list[RelationOption]:
        options: list[RelationOption] = []
        for relation_id in range(self.data_loader.number_of_relations):
            relation_name = self.data_loader.id_to_relation_mapping[relation_id]
            options.append(
                RelationOption(
                    relation_id=relation_id,
                    label=relation_name,
                    relation_name=relation_name,
                    direction="forward",
                )
            )
            inverse_id = relation_id + self.data_loader.number_of_relations
            options.append(
                RelationOption(
                    relation_id=inverse_id,
                    label=f"inverse:{relation_name}",
                    relation_name=self.data_loader.id_to_relation_mapping.get(inverse_id, f"inverse:{relation_name}"),
                    direction="inverse",
                    inverse_of=relation_name,
                )
            )
        return options

    @staticmethod
    def _build_relation_lookup(options: list[RelationOption]) -> dict[str, RelationOption]:
        lookup: dict[str, RelationOption] = {}
        for option in options:
            keys = {
                str(option.relation_id),
                option.label,
                option.label.casefold(),
                option.relation_name,
                option.relation_name.casefold(),
            }
            if option.inverse_of is not None:
                keys.add(f"reverse:{option.inverse_of}")
                keys.add(f"reverse:{option.inverse_of}".casefold())
            for key in keys:
                lookup[key] = option
        return lookup

    @staticmethod
    def _pubmed_query(query_entity: str, relation: RelationOption, candidate: str) -> str:
        if relation.direction == "inverse" and relation.inverse_of:
            relation_text = relation.inverse_of.replace("_", " ")
        else:
            relation_text = relation.relation_name.replace("_", " ")
        return f'"{query_entity}" "{candidate}" "{relation_text}"'
