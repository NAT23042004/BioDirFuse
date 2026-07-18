from __future__ import annotations

from enum import Enum
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from biodirfuse.config.schema import ModelConfig
from biodirfuse.dataloader import DataLoader, LoaderMode

from .embeddings import CPEmbeddings
from .refinement import ContextualRelationRefinement as CRR
from .refinement import GatedFusionCRR, N3Regularizer, RelationRefinementModule


class EdgeType(Enum):
    FORWARD = 0
    BACKWARD = 1
    SELF_LOOP = 2


def get_edge_type(relation_ids: Tensor, number_of_relations: int) -> Tensor:
    """
    Classify each edge by its relation direction.
    """
    edge_type = torch.zeros(relation_ids.shape[0], dtype=torch.long, device=relation_ids.device)
    edge_type[relation_ids < number_of_relations] = EdgeType.FORWARD.value
    edge_type[relation_ids >= number_of_relations] = EdgeType.BACKWARD.value
    edge_type[relation_ids == 2 * number_of_relations] = EdgeType.SELF_LOOP.value
    return edge_type


class GNNLayer(nn.Module):
    """
    Single message-passing layer of BioDirFuse.
    """

    def __init__(
        self,
        hidden_dimension: int,
        attention_dimension: int,
        number_of_relations: int,
        number_of_entities: int,
        refinement_module: RelationRefinementModule,
        cp_embedding: CPEmbeddings,
        use_dqap: bool = False,  # Direction-aware Query Attention
        number_of_nodes_topk: int = -1,
        number_of_edges_topk: int = -1,
        tau: float = 1.0,
        activation_function=lambda x: x,
    ) -> None:
        super().__init__()

        self.hidden_dimension = hidden_dimension
        self.attention_dimension = attention_dimension
        self.number_of_relations = number_of_relations
        self.number_of_entities = number_of_entities
        self.number_of_nodes_topk = number_of_nodes_topk
        self.number_of_edges_topk = number_of_edges_topk
        self.tau = tau
        self.activation_function = activation_function
        self.use_dqap = use_dqap

        self.refinement_module = refinement_module
        self.cp_embedding = cp_embedding

        # DQAP: three separate matrices indexed by edge type [3, A, D]
        # Original: single shared matrix via nn.Linear
        if self.use_dqap:
            # Stored as parameter tensors [3, attn_dim, hidden_dim]
            self.W_s_dqap = nn.Parameter(torch.empty(3, attention_dimension, hidden_dimension))
            self.W_r_dqap = nn.Parameter(torch.empty(3, attention_dimension, hidden_dimension))
            self.W_qr_dqap = nn.Parameter(torch.empty(3, attention_dimension, hidden_dimension))
            nn.init.kaiming_uniform_(self.W_s_dqap, a=0.01)
            nn.init.kaiming_uniform_(self.W_r_dqap, a=0.01)
            nn.init.kaiming_uniform_(self.W_qr_dqap, a=0.01)
            self.W_attn_scalar = nn.Linear(attention_dimension, 1)
        else:
            # Attention projections
            self.W_s_attn = nn.Linear(hidden_dimension, attention_dimension, bias=False)
            self.W_r_attn = nn.Linear(hidden_dimension, attention_dimension, bias=False)
            self.W_qr_attn = nn.Linear(hidden_dimension, attention_dimension)

            # Main attention weight projection
            self.w_alpha = nn.Linear(attention_dimension, 1)

        # Message output projection
        self.W_h = nn.Linear(hidden_dimension, hidden_dimension, bias=False)

        # Node sampling projection
        self.W_sampling = nn.Linear(hidden_dimension, 1, bias=False)

    def softmax(self, x: Tensor) -> Tensor:
        if self.training and self.tau > 0:
            return F.gumbel_softmax(x, tau=self.tau, hard=False, dim=-1)
        return F.softmax(x, dim=-1)

    def _attention_logit(
        self,
        head_entity_embeddings: Tensor,
        refined_relation_embeddings: Tensor,
        query_relation_embeddings: Tensor,
        relation_ids: Tensor,
    ) -> Tensor:
        """
        Compute the pre-sigmoid attention logit shared by both paths.
        """
        if self.use_dqap:
            # Classify each edge by relation direction
            edge_type = get_edge_type(relation_ids, self.number_of_relations)

            W_s_selected = self.W_s_dqap[edge_type]  # (number_of_edges, attention_dimension, hidden_dimension)
            W_r_selected = self.W_r_dqap[edge_type]
            W_qr_selected = self.W_qr_dqap[edge_type]

            # Use bmm instead of einsum for better CUDA stability on large tensors
            # (E, A, D) @ (E, D, 1) -> (E, A, 1) -> (E, A)
            projected_s = torch.bmm(W_s_selected, head_entity_embeddings.unsqueeze(-1)).squeeze(-1)
            projected_r = torch.bmm(W_r_selected, refined_relation_embeddings.unsqueeze(-1)).squeeze(-1)
            projected_qr = torch.bmm(W_qr_selected, query_relation_embeddings.unsqueeze(-1)).squeeze(-1)

            return self.W_attn_scalar(F.relu(projected_s + projected_r + projected_qr))

        attention_logit_A = F.relu(
            self.W_s_attn(head_entity_embeddings)
            + self.W_r_attn(refined_relation_embeddings)
            + self.W_qr_attn(query_relation_embeddings)
        )
        return self.w_alpha(attention_logit_A)

    def _compute_attention(
        self,
        head_entity_embeddings: Tensor,
        refined_relation_embeddings: Tensor,
        query_relation_embeddings: Tensor,
        relation_ids: Tensor,
    ) -> Tensor:
        """
        Compute per-edge attention weights.

        Args:
            head_entity_embeddings: (number_of_edges, hidden_dimension)
            refined_relation_embeddings: (number_of_edges, hidden_dimension)
            query_relation_embeddings: (number_of_edges, hidden_dimension)
            relation_ids: (number_of_edges,)
        Returns:
            Tensor: (number_of_edges, 1)
        """
        return torch.sigmoid(
            self._attention_logit(
                head_entity_embeddings,
                refined_relation_embeddings,
                query_relation_embeddings,
                relation_ids,
            )
        )

    def forward(
        self,
        query_subject_entity_indices: Tensor,
        query_relation_indices: Tensor,
        hidden_states: Tensor,
        edges: Tensor,
        nodes: Tensor,
        old_nodes_new_idx: Tensor,
        batch_size: int,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Single GNN layer forward pass.

        Args:
            query_subject_entity_indices: (batch_size,)
            query_relation_indices: (batch_size,)
            hidden_states: (batch_size, hidden_dimension)
            edges: (number_of_edges, 6) with (batch_idx, head, relation, tail, head_idx, tail_idx)
            nodes: (number_of_nodes, 2)
            old_nodes_new_idx: (number_of_nodes,)
            batch_size: int
        Returns:
            hidden_states: (number_of_nodes, hidden_dimension)
            nodes: (number_of_nodes, 2)
            bool_mask: (number_of_nodes,)
        """
        head_entity_idx = edges[:, 1]
        relation_idx = edges[:, 2]
        tail_entity_idx = edges[:, 3]
        head_node_idx = edges[:, 4]
        tail_node_idx = edges[:, 5]
        batch_idx_edge = edges[:, 0]

        number_of_nodes = nodes.shape[0]

        # Entity and relation embeddings
        hidden_state_head = hidden_states[head_node_idx]  # (number_of_edges, hidden_dimension)
        entity_embedding_head = self.cp_embedding.head_entity_embeddings(head_entity_idx)
        entity_embedding_tail = self.cp_embedding.tail_entity_embeddings(tail_entity_idx)
        relation_embedding_previous_layer = self.cp_embedding.relation_embeddings(relation_idx)

        # Query relation embedding (broadcast to each edge via batch index)
        query_relation_embedding_batch = self.cp_embedding.forward(query_subject_entity_indices, query_relation_indices)
        query_relation_embedding = query_relation_embedding_batch[batch_idx_edge]

        # Relation refinement (CRR or GatedFusionCRR)
        refined_relation_embedding = self.refinement_module(
            relation_embedding_previous_layer, entity_embedding_head, entity_embedding_tail
        )

        # Edge sampling
        if self.number_of_edges_topk > 0:
            # Compute attention weights
            attn_raw = self._attention_logit(
                hidden_state_head,
                refined_relation_embedding,
                query_relation_embedding,
                relation_idx,
            ).squeeze(-1)  # (number_of_edges,)
            edge_probabilities = F.gumbel_softmax(attn_raw, tau=1, hard=False)
            topk_idx = torch.argsort(edge_probabilities, descending=True)[: self.number_of_edges_topk]
            hard_mask = torch.zeros(attn_raw.shape[0], device=attn_raw.device, dtype=attn_raw.dtype)
            hard_mask[topk_idx] = 1
            # Straight-through estimator
            attn_raw = attn_raw * (hard_mask - edge_probabilities.detach() + edge_probabilities)
            alpha = torch.sigmoid(attn_raw).unsqueeze(-1)
        else:
            alpha = self._compute_attention(
                hidden_state_head, refined_relation_embedding, query_relation_embedding, relation_idx
            )

        # Message aggregation
        message = alpha * (hidden_state_head + refined_relation_embedding)
        message_agg = torch.zeros((number_of_nodes, self.hidden_dimension), device=message.device, dtype=message.dtype)
        message_agg.index_add_(0, tail_node_idx.contiguous(), message.contiguous())
        hidden_new = self.activation_function(self.W_h(message_agg))
        hidden_new = hidden_new.clone()

        # Node sampling
        # When topk <= 0 or topk >= n_ent, all nodes survive (no sampling).
        # The reference uses topk=800 on UMLS (135 entities) to effectively
        # disable sampling.
        if self.number_of_nodes_topk <= 0 or self.number_of_nodes_topk >= self.number_of_entities:
            return hidden_new, nodes, torch.ones(number_of_nodes, device=hidden_new.device, dtype=torch.bool), alpha

        # Identify newly introduced nodes
        device = nodes.device
        tmp = torch.ones(number_of_nodes, device=device)
        tmp[old_nodes_new_idx] = 0
        bool_diff = tmp.bool()
        diff_nodes = nodes[bool_diff]

        # Compute importance scores for new nodes only
        diff_logits = self.W_sampling(hidden_new[bool_diff]).squeeze(-1)

        # Project to full [B, number_of_entities] score space for Top-K selection
        node_scores = torch.full(
            (batch_size, self.number_of_entities), float("-inf"), device=hidden_new.device, dtype=hidden_new.dtype
        )
        node_scores[diff_nodes[:, 0], diff_nodes[:, 1]] = diff_logits

        # Gumbel-Softmax during training, Softmax during eval
        node_scores = self.softmax(node_scores)

        # Select Top-K per query
        topk_idx = torch.topk(node_scores, self.number_of_nodes_topk, dim=1).indices.reshape(-1)
        topk_batch = (
            torch.arange(batch_size, device=hidden_new.device).repeat(self.number_of_nodes_topk, 1).T.reshape(-1)
        )
        batch_topk = torch.zeros(
            (batch_size, self.number_of_entities), device=hidden_new.device, dtype=hidden_new.dtype
        )
        batch_topk[topk_batch, topk_idx] = 1

        # Build boolean mask for which nodes survive sampling
        bool_sampled = batch_topk[diff_nodes[:, 0], diff_nodes[:, 1]].bool()
        bool_keep = ~bool_diff
        bool_keep[bool_diff] = bool_sampled

        # Straight-through for node scores
        hard_node = batch_topk[diff_nodes[:, 0], diff_nodes[:, 1]]
        soft_node = node_scores[diff_nodes[:, 0], diff_nodes[:, 1]]

        # Safe functional update for autograd stability
        ste_multiplier = (hard_node - soft_node.detach() + soft_node).unsqueeze(-1)

        # Create an expansion of multipliers to match hidden_new shape
        all_multipliers = torch.ones((number_of_nodes, 1), device=hidden_new.device, dtype=hidden_new.dtype)
        # Ensure dtype match for Half/Float mixed precision (AMP)
        all_multipliers[bool_diff] = ste_multiplier.to(hidden_new.dtype)

        # Functional update that is safer for backprop
        hidden_new_out = hidden_new * all_multipliers

        # Return only surviving nodes
        # bool_keep marks which entries in 'nodes' (from get_neighbors) are either
        # old nodes or new nodes that survived sampling.
        nodes_out = nodes[bool_keep]
        hidden_out = hidden_new_out[bool_keep]

        return hidden_out, nodes_out, bool_keep, alpha


class GNNModel(nn.Module):
    """
    Full BioDirFuse model: stacks GNNLayer instances over ℓ propagation steps.
    """

    def __init__(
        self,
        config: ModelConfig,
        data_loader: DataLoader,
    ) -> None:
        super().__init__()

        self.number_of_layers = config.number_of_layers
        self.hidden_dimension = config.hidden_dimension
        self.attention_dimension = config.attention_dimension
        self.relation_embedding_dimension = config.relation_embedding_dimension
        self.number_of_layers = config.number_of_layers
        self.number_of_nodes_topk = config.number_of_nodes_topk
        self.number_of_edges_topk = config.number_of_edges_topk
        self.tau = config.tau
        self.dropout = config.dropout
        self.gate = config.gate

        self.Lambda = config.Lambda
        self.use_gated_fusion = config.use_gated_fusion
        self.refinement_cell = config.refinement_cell
        self.use_dqap = config.use_dqap
        self.use_n3_regularization = config.use_n3_regularization
        self.regularization_weight = config.regularization_weight
        self.initial_size = config.initial_size

        self.data_loader = data_loader
        self.number_of_entities = data_loader.number_of_entities
        self.number_of_relations = data_loader.number_of_relations

        #  Activation
        activation_function_mapping = {"relu": nn.ReLU(), "tanh": torch.tanh, "idd": lambda x: x}
        self.activation_function = activation_function_mapping[config.activation_function]

        #  Refinement module
        if self.use_gated_fusion:
            self.refinement_module = GatedFusionCRR(
                hidden_dimension=self.hidden_dimension,
                relation_embedding_dimension=self.relation_embedding_dimension,
                cell_type=self.refinement_cell,
            )
        else:
            self.refinement_module = CRR(
                hidden_dimension=self.hidden_dimension,
                relation_embedding_dimension=self.relation_embedding_dimension,
                cell_type=self.refinement_cell,
            )

        #  Shared embedding module
        self.cp_embed = CPEmbeddings(
            number_of_entities=self.number_of_entities,
            number_of_relations=self.number_of_relations,
            hidden_dimension=self.hidden_dimension,
            relation_embedding_dimension=self.relation_embedding_dimension,
            refinement_module=self.refinement_module,
            initial_size=config.initial_size,
        )

        #  GNN layers
        layers = []
        for i in range(self.number_of_layers):
            i_topk = (
                self.number_of_nodes_topk
                if isinstance(self.number_of_nodes_topk, int)
                else self.number_of_nodes_topk[i]
            )
            layers.append(
                GNNLayer(
                    hidden_dimension=self.hidden_dimension,
                    attention_dimension=self.attention_dimension,
                    number_of_relations=self.number_of_relations,
                    number_of_entities=self.number_of_entities,
                    refinement_module=self.refinement_module,
                    cp_embedding=self.cp_embed,
                    use_dqap=self.use_dqap,
                    number_of_nodes_topk=i_topk,
                    number_of_edges_topk=self.number_of_edges_topk,
                    tau=self.tau,
                    activation_function=self.activation_function,
                )
            )
        self.gnn_layers = nn.ModuleList(layers)

        self.dropout = nn.Dropout(self.dropout)
        self.W_final = nn.Linear(self.hidden_dimension, 1, bias=False)

        self.gate_type = self.gate  # preserve string before overwriting
        if self.gate_type == "LSTM":
            self.gate = nn.LSTM(self.hidden_dimension, self.hidden_dimension)
        elif self.gate_type == "GRU":
            self.gate = nn.GRU(self.hidden_dimension, self.hidden_dimension)
        else:
            raise ValueError(f"Unsupported gate type: {self.gate_type}. Use 'LSTM' or 'GRU'.")

        #  Regularizer
        if self.use_n3_regularization:
            self.regularizer = N3Regularizer(self.regularization_weight)

    #  Helpers

    def update_topk(self, topk_list: list[int]) -> None:
        """Update per-layer Top-K node counts after loading a checkpoint."""
        assert len(topk_list) == self.number_of_layers
        for i, layer in enumerate(self.gnn_layers):
            layer.number_of_nodes_topk = topk_list[i]

    def freeze_sampling_weights(self) -> None:
        """Freeze W_sampling parameters in all layers (used in two-stage training)."""
        for layer in self.gnn_layers:
            for p in layer.W_sampling.parameters():
                p.requires_grad = False

    def forward(
        self,
        head_entity_indices: Tensor | List[int],
        relation_indices: Tensor | List[int],
        mode: LoaderMode = LoaderMode.TRAIN,
        trace: list | None = None,
    ) -> Tuple[Tensor, Tensor | None]:
        """
        Full model forward pass over ℓ GNN layers.

        When ``trace`` is a list (intended for single-query TEST inference), each
        propagation step appends a record ``{"layer", "edges", "frontier"}`` of
        the expanded edges and surviving entity ids. This is append-only
        observation and does not affect the computation in any way.
        """
        device = self.cp_embed.head_entity_embeddings.weight.device
        batch_size = len(head_entity_indices)

        if isinstance(head_entity_indices, list):
            query_head_entity_indices = torch.LongTensor(head_entity_indices).to(device)
            query_relation_indices = torch.LongTensor(relation_indices).to(device)
        else:
            query_head_entity_indices = head_entity_indices.to(device)
            query_relation_indices = relation_indices.to(device)

        #  Initial node set: one node per query (the subject entity)
        nodes = torch.cat(
            [torch.arange(batch_size).unsqueeze(1).to(device), query_head_entity_indices.unsqueeze(1)], dim=1
        )  # (batch_size, 2)

        #  Initial hidden state: head entity embeddings
        hidden_state = self.cp_embed.head_entity_embeddings(query_head_entity_indices)  # (batch_size, hidden_dimension)
        hidden_state = self.dropout(hidden_state)

        # GRU uses a plain tensor h0; LSTM uses a (h, c) tuple.
        if self.gate_type == "GRU":
            h0 = hidden_state.unsqueeze(0)  # (1, batch_size, hidden_dimension)
        else:  # LSTM
            h0_h = hidden_state.unsqueeze(0)
            h0_c = torch.zeros_like(h0_h)
            h0 = (h0_h, h0_c)

        #  Layer-by-layer propagation
        for i in range(self.number_of_layers):
            nodes, edges, old_nodes_new_idx = self.data_loader.get_neighbors(nodes.data.cpu().numpy(), mode=mode)
            nodes = nodes.to(device)
            edges = edges.to(device)
            old_nodes_new_idx = old_nodes_new_idx.to(device)
            number_of_nodes = nodes.shape[0]

            # Expand hidden_state to current expanded node set so it can be indexed by edges
            expanded_hidden_state = torch.zeros(
                number_of_nodes, self.hidden_dimension, device=device, dtype=hidden_state.dtype
            )
            expanded_hidden_state.index_copy_(0, old_nodes_new_idx, hidden_state)

            hidden_state, nodes, bool_mask, edge_attention = self.gnn_layers[i](
                query_head_entity_indices,
                query_relation_indices,
                expanded_hidden_state,
                edges,
                nodes,
                old_nodes_new_idx,
                batch_size,
            )

            if trace is not None:
                # edges columns: [batch_idx, head, rel, tail, head_local, tail_local].
                # edge_attention is the per-edge attention alpha (shape (E,1)),
                # aligned 1:1 with `edges`; append-only observation, no effect on compute.
                trace.append(
                    {
                        "layer": i,
                        "edges": edges[:, 1:4].detach().cpu().numpy().copy(),
                        "frontier": nodes[:, 1].detach().cpu().numpy().copy(),
                        "attention": edge_attention.reshape(-1).detach().cpu().numpy().copy(),
                    }
                )

            # Expand h0 to current node set and mask to surviving nodes
            if self.gate_type == "GRU":
                new_h = torch.zeros(1, number_of_nodes, hidden_state.shape[1], device=device, dtype=h0.dtype)
                new_h.index_copy_(1, old_nodes_new_idx, h0.contiguous())
                h0 = new_h[:, bool_mask, :].contiguous()
            else:  # LSTM
                h0_h, h0_c = h0
                new_h = torch.zeros(1, number_of_nodes, hidden_state.shape[1], device=device, dtype=h0_h.dtype)
                new_h.index_copy_(1, old_nodes_new_idx, h0_h.contiguous())
                new_h = new_h[:, bool_mask, :].contiguous()
                new_c = torch.zeros(1, number_of_nodes, hidden_state.shape[1], device=device, dtype=h0_c.dtype)
                new_c.index_copy_(1, old_nodes_new_idx, h0_c.contiguous())
                new_c = new_c[:, bool_mask, :].contiguous()
                h0 = (new_h, new_c)

            # Gate between layers
            hidden_state = self.dropout(hidden_state).unsqueeze(0).contiguous()
            hidden_state, h0 = self.gate(hidden_state, h0)
            hidden_state = hidden_state.squeeze(0).contiguous()

        # Final scoring
        gnn_scores = self.W_final(hidden_state).squeeze(-1)  # (number_of_nodes,)

        # CP score: φ(qe, qr, qa) using final refined query relation.
        # Compute it for every candidate entity so unreachable true answers do
        # not inherit the default zero score and rank first by tie handling.
        refined_query_relations = self.cp_embed.forward(query_head_entity_indices, query_relation_indices)
        all_cp_scores = self.cp_embed.score_triplets(query_head_entity_indices, refined_query_relations)

        batch_idx = nodes[:, 0]  # (number_of_nodes,)
        cp_scores = all_cp_scores[batch_idx, nodes[:, 1]]  # (number_of_nodes,)

        # Hybrid score: visited nodes get GNN + CP; unvisited nodes retain the
        # CP fallback, preserving a meaningful score for the full candidate set.
        scores = self.Lambda * gnn_scores + (1 - self.Lambda) * cp_scores  # (number_of_nodes,)
        scores_all = (1 - self.Lambda) * all_cp_scores
        scores_all[nodes[:, 0], nodes[:, 1]] = scores  # (batch_size, number_of_entities)

        # Regularization (train only)
        if mode == LoaderMode.TRAIN and self.use_n3_regularization:
            regularization_loss = self.regularizer(self.cp_embed.regularization_factors())
            return scores_all, regularization_loss

        return scores_all, None
