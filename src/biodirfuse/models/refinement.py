from __future__ import annotations

from abc import abstractmethod
from typing import Literal, Tuple

import torch
from torch import Tensor, nn


class RelationRefinementModule(nn.Module):
    """
    Abstract class for Relation Refinement module.
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(
        self,
        relation_embeddings_previous_layer: Tensor,
        head_entity_embeddings: Tensor,
        tail_entity_embeddings: Tensor | None = None,
    ) -> Tensor:
        pass


# ---------------------------------------------------------------------------
#  Cell-type registry — maps config strings to PyTorch cell classes
# ---------------------------------------------------------------------------
CellType = Literal["LSTMCell", "GRUCell", "RNNCell"]

CELL_REGISTRY: dict[str, type] = {
    "LSTMCell": nn.LSTMCell,
    "GRUCell": nn.GRUCell,
    "RNNCell": nn.RNNCell,
}


class ContextualRelationRefinement(RelationRefinementModule):
    """
    Cell-agnostic Contextual Relation Refinement (CRR).

    Refines relation embeddings conditioned on head entity embeddings using
    any recurrent cell (LSTMCell, GRUCell, RNNCell).  The original paper
    hard-coded LSTMCell; this generalisation allows fair ablation across
    cell types.
    """

    def __init__(
        self,
        hidden_dimension: int,
        relation_embedding_dimension: int,
        cell_type: CellType = "LSTMCell",
    ) -> None:
        super().__init__()

        self.hidden_dimension = hidden_dimension
        self.cell_type = cell_type

        cell_class = CELL_REGISTRY[cell_type]
        self.cell = cell_class(input_size=relation_embedding_dimension, hidden_size=hidden_dimension)

    # ------------------------------------------------------------------
    #  Internal helper — hides LSTM (h, c) vs GRU/RNN (h) difference
    # ------------------------------------------------------------------
    def _apply_cell(self, input_tensor: Tensor, hidden_state: Tensor) -> Tensor:
        """
        Run the recurrent cell for one step.

        Args:
            input_tensor:  (batch, input_size)   — relation embedding
            hidden_state:  (batch, hidden_size)   — head entity embedding
        Returns:
            output:        (batch, hidden_size)
        """
        if self.cell_type == "LSTMCell":
            cell_state = torch.zeros_like(hidden_state)
            output, _ = self.cell(input_tensor, (hidden_state, cell_state))
        else:  # GRUCell / RNNCell
            output = self.cell(input_tensor, hidden_state)
        return output

    def forward(
        self,
        relation_embeddings_previous_layer: Tensor,
        head_entity_embeddings: Tensor,
        tail_entity_embeddings: Tensor | None = None,
    ) -> Tensor:
        """
        Refine relation embeddings conditioned on head entity.

        ``tail_entity_embeddings`` is accepted but ignored — this keeps the
        call signature uniform across all refinement modules so that
        CPEmbeddings and GNNLayer never need ``isinstance`` checks.
        """
        return self._apply_cell(relation_embeddings_previous_layer, head_entity_embeddings)


class GatedFusionCRR(ContextualRelationRefinement):
    """
    CRR + lightweight tail-entity gated fusion.  Cell-agnostic.

    After the base cell produces ``e_mid`` from (relation, head), a learned
    gate blends ``e_mid`` with a projection of the tail entity embedding::

        gate  = σ(W_g · [e_mid ∥ e_tail])
        e'_r  = gate ⊙ e_mid  +  (1 − gate) ⊙ W_t(e_tail)

    When ``tail_entity_embeddings`` is ``None`` (e.g. in the CP scoring
    path where the tail is unknown), the module gracefully falls back to
    plain CRR output ``e_mid``.

    Extra parameters (vs CRR):  W_g ∈ ℝ^{2D×D}  +  W_t ∈ ℝ^{D×D}
    """

    def __init__(
        self,
        hidden_dimension: int,
        relation_embedding_dimension: int,
        cell_type: CellType = "LSTMCell",
    ) -> None:
        super().__init__(hidden_dimension, relation_embedding_dimension, cell_type)

        # Tail-entity gating layers
        self.W_gate = nn.Linear(2 * hidden_dimension, hidden_dimension)
        self.W_tail = nn.Linear(hidden_dimension, hidden_dimension, bias=False)

    def forward(
        self,
        relation_embeddings_previous_layer: Tensor,
        head_entity_embeddings: Tensor,
        tail_entity_embeddings: Tensor | None = None,
    ) -> Tensor:
        """
        Refine relation embeddings with optional tail-entity gated fusion.
        """
        e_mid = self._apply_cell(relation_embeddings_previous_layer, head_entity_embeddings)

        if tail_entity_embeddings is None:
            return e_mid  # Graceful fallback — behaves like CRR

        # Gated fusion
        gate = torch.sigmoid(self.W_gate(torch.cat([e_mid, tail_entity_embeddings], dim=-1)))
        return gate * e_mid + (1 - gate) * self.W_tail(tail_entity_embeddings)


class N3Regularizer(nn.Module):
    """
    N3 regularization over CP embedding magnitudes.
    """

    def __init__(self, weight: float) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, factors: Tuple[Tensor, ...]) -> Tensor:
        """ """
        norm = torch.zeros(1, device=factors[0].device)
        for factor in factors:
            norm = norm + self.weight * torch.sum(torch.abs(factor) ** 3)
        return norm / factors[0].shape[0]
