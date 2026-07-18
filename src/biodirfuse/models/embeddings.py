from typing import Tuple

import torch as torch
from torch import Tensor, nn

from .refinement import RelationRefinementModule


class CPEmbeddings(nn.Module):
    """
    Canonical Polyadic (CP) decomposition embedding module.
    """

    def __init__(
        self,
        number_of_entities: int,
        number_of_relations: int,
        hidden_dimension: int,
        relation_embedding_dimension: int,
        refinement_module: RelationRefinementModule,
        initial_size: float = 1e-3,
    ) -> None:
        """
        Initialize CP decomposition embeddings.

        Args:
            number_of_entities: Total number of entities in the knowledge graph.
            number_of_relations: Total number of relations in the knowledge graph.
            hidden_dimension: Dimensionality of entity embeddings.
            relation_embedding_dimension: Dimensionality of relation embeddings.
            initial_size: Scale for uniform weight initialization.  Default is 1e-3.
        """
        super().__init__()

        self.number_of_entities = number_of_entities
        self.number_of_relations = number_of_relations
        self.hidden_dimension = hidden_dimension
        self.relation_embedding_dimension = relation_embedding_dimension

        self.head_entity_embeddings = nn.Embedding(self.number_of_entities, self.hidden_dimension)
        self.tail_entity_embeddings = nn.Embedding(self.number_of_entities, self.hidden_dimension)
        self.relation_embeddings = nn.Embedding(self.number_of_relations * 2 + 1, self.relation_embedding_dimension)

        self.refinement_module = refinement_module

        # Weight initialization
        nn.init.uniform_(
            self.head_entity_embeddings.weight, a=-initial_size, b=initial_size
        )  # (number_of_entities, hidden_dimension)
        nn.init.uniform_(
            self.tail_entity_embeddings.weight, a=-initial_size, b=initial_size
        )  # (number_of_entities, hidden_dimension)
        nn.init.uniform_(
            self.relation_embeddings.weight, a=-initial_size, b=initial_size
        )  # (number_of_relations * 2 + 1, relation_embedding_dimension)

    def forward(self, head_entity_indices: Tensor, relation_indices: Tensor) -> Tensor:
        """
        Refine relation embeddings conditioned on head entity.
        """
        head_entity_embeddings = self.head_entity_embeddings(head_entity_indices)  # (batch_size, hidden_dimension)
        relation_embeddings = self.relation_embeddings(relation_indices)  # (batch_size, relation_embedding_dimension)

        # Polymorphic call — no isinstance checks needed
        refined_relation = self.refinement_module(
            relation_embeddings, head_entity_embeddings, tail_entity_embeddings=None
        )
        return refined_relation  # (batch_size, hidden_dimension)

    def score_triplets(
        self, head_entity_indices: Tensor, relation_embeddings: Tensor, all_tail_entity_embeddings: bool = True
    ) -> Tensor:
        """
        Compute CP decomposition score φ(h, r, t) for all candidate entities.

        Args:
            head_entity_indices: Tensor of shape (batch_size,) containing indices of head entities.
            relation_embeddings: Tensor of shape (batch_size, hidden_dimension) containing refined relation embeddings.
            all_tail_entity_embeddings: If True, compute scores against all tail entities. If False, compute scores against a specific set of tail entities.

        Returns:
            Tensor of shape (batch_size, number_of_entities) containing scores for all candidate tail entities
        """
        head_entity_embeddings = self.head_entity_embeddings(head_entity_indices)  # (batch_size, hidden_dimension)
        head_relations = (
            head_entity_embeddings * relation_embeddings
        )  # (batch_size, hidden_dimension) element-wise product
        scores = head_relations @ self.tail_entity_embeddings.weight.t()  # (batch_size, number_of_entities)
        return scores

    def regularization_factors(self) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Return embedding weight tensors for N3 regularization.

        Returns:
            Tuple containing head entity embedding weights, relation embedding weights, and tail entity embedding weights.
        """
        return self.head_entity_embeddings.weight, self.relation_embeddings.weight, self.tail_entity_embeddings.weight

    @property
    def head_entity_weights(self) -> Tensor:
        """Head entity embedding matrix."""
        return self.head_entity_embeddings.weight

    @property
    def tail_entity_weights(self) -> Tensor:
        """Tail entity embedding matrix."""
        return self.tail_entity_embeddings.weight

    @property
    def relation_weights(self) -> Tensor:
        """Relation embedding matrix."""
        return self.relation_embeddings.weight
