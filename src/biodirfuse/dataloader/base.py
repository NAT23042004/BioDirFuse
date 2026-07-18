from __future__ import annotations

import os
import random
from abc import ABC, abstractmethod
from collections import defaultdict
from enum import Enum
from typing import Dict, List, Tuple

import numpy as np
import torch
from loguru import logger
from scipy.sparse import csr_matrix

from biodirfuse.config.schema import DataloaderConfig

RELATIONS_FILE_NAME = "relations.txt"
ENTITIES_FILE_NAME = "entities.txt"
TRAIN_FILE_NAME = "train.txt"
VALID_FILE_NAME = "valid.txt"
TEST_FILE_NAME = "test.txt"


LOADER_REGISTRY = {}


class LoaderMode(Enum):
    TRAIN = "train"
    VALID = "valid"
    TEST = "test"


class DataLoader(ABC):
    """
    Abstract base class for data loaders.
    """

    def __init__(
        self,
        config: DataloaderConfig,
    ):
        """
        Initializes the DataLoader.

        Args:
            config (DataloaderConfig): Pydantic configuration object containing data_path,
                max_BKG_triples, fact_ratio, enable_remove_1hop_edges, training_protocol,
                evaluation_protocol, and BKG_list.
        """
        self.data_path = config.data_path
        self.max_BKG_triples = config.max_BKG_triples
        self.fact_ratio = config.fact_ratio
        self.enable_remove_1hop_edges = config.enable_remove_1hop_edges
        self.training_protocol = config.training_protocol
        self.evaluation_protocol = config.evaluation_protocol
        self.BKG_list = config.BKG_list

        # Initialize mappings and counters
        self.number_of_entities: int = 0
        self.number_of_relations: int = 0
        self.number_of_relation_ids: int = 0
        self._uses_full_relation_schema: bool = False
        self.entity_to_id_mapping: Dict[str, int] = {}
        self.relation_to_id_mapping: Dict[str, int] = {}
        self.id_to_entity_mapping: Dict[int, str] = {}
        self.id_to_relation_mapping: Dict[int, str] = {}

        self.filters: Dict[Tuple[int, int], set] = defaultdict(set)

        # Triples
        self.train_triples: List[List[int, int, int]] | None = None
        self.valid_triples: List[List[int, int, int]] | None = None
        self.test_triples: List[List[int, int, int]] | None = None
        self.BKG_triples: List[List[int, int, int]] | None = None

        # Data splits
        self.train_forward_data: np.ndarray | None = None
        self.train_data: np.ndarray | None = None
        self.valid_data: np.ndarray | None = None
        self.test_data: np.ndarray | None = None
        self.bkg_data: np.ndarray | None = None
        self.combined_data: np.ndarray | None = None

        # Graph structures
        self.KG: np.ndarray | None = None
        self.subject_index: csr_matrix | None = None
        self.test_KG: np.ndarray | None = None
        self.test_subject_index: csr_matrix | None = None

        # Evaluation queries and answers
        self.valid_queries: np.ndarray | None = None
        self.valid_answers: List[np.ndarray] | None = None
        self.test_queries: np.ndarray | None = None
        self.test_answers: List[np.ndarray] | None = None

        # Load entities and relations if they exist, otherwise log a warning
        entity_file_path = os.path.join(self.data_path, ENTITIES_FILE_NAME)
        relation_file_path = os.path.join(self.data_path, RELATIONS_FILE_NAME)
        if os.path.exists(entity_file_path):
            logger.info(f"Loading entities from {entity_file_path}...")
            with open(entity_file_path) as f:
                for line in f:
                    entity = line.strip()
                    if entity not in self.entity_to_id_mapping:
                        self.entity_to_id_mapping[entity] = self.number_of_entities
                        self.id_to_entity_mapping[self.number_of_entities] = entity
                        self.number_of_entities += 1
        else:
            logger.warning(f"Entities file not found at {entity_file_path}. It will be created during loading.")

        if os.path.exists(relation_file_path):
            logger.info(f"Loading relations from {relation_file_path}...")
            with open(relation_file_path) as f:
                relations = [line.strip() for line in f if line.strip()]
                for relation_id, relation in enumerate(relations):
                    if relation not in self.relation_to_id_mapping:
                        self.relation_to_id_mapping[relation] = relation_id
                        self.id_to_relation_mapping[relation_id] = relation

                self.number_of_relation_ids = len(relations)
                self.number_of_relations = self._infer_number_of_forward_relations(relations)
                self._uses_full_relation_schema = self.number_of_relation_ids == 2 * self.number_of_relations + 1
                logger.info(
                    f"Loaded relation schema with {self.number_of_relations} forward relations "
                    f"and {self.number_of_relation_ids} total relation IDs."
                )
        else:
            logger.warning(f"Relations file not found at {relation_file_path}. It will be created during loading.")

        # Load triples and build graphs
        self.train_triples = self._load_triples(TRAIN_FILE_NAME)
        self.valid_triples = self._load_triples(VALID_FILE_NAME)
        self.test_triples = self._load_triples(TEST_FILE_NAME)
        self.BKG_triples = self._load_BKG_triples()

        # Convert triples to numpy arrays for efficient processing and create combined data for shuffling
        self.train_data = np.array(self.train_triples)
        self.valid_data = np.array(self.valid_triples)
        self.test_data = np.array(self.test_triples)
        self.bkg_data = np.array(self.BKG_triples) if self.BKG_triples else np.empty((0, 3), dtype=int)
        self.combined_data = np.concatenate([self.bkg_data, self.train_data], axis=0)

        # Shuffle training data and split into background and training sets
        logger.info("Shuffling training data...")
        self.shuffle_train_data()

        # Load the test graph
        logger.info("Loading test graph...")
        self._load_test_graph(self.combined_data)

        # Load query-answer pairs for validation and testing
        logger.info("Loading query-answer pairs for validation and testing...")
        self.valid_queries, self.valid_answers = self._load_query(self._evaluation_triples(self.valid_data))
        self.test_queries, self.test_answers = self._load_query(self._evaluation_triples(self.test_data))

        for filter in self.filters:
            self.filters[filter] = list(self.filters[filter])

        logger.info(
            f"Data loading complete. Loaded {self.number_of_entities} entities, {self.number_of_relations} relations, "
            f"{len(self.train_triples)} training triples, {len(self.valid_triples)} validation triples, {len(self.test_triples)} test triples, and {len(self.BKG_triples)} background triples."
        )

    @abstractmethod
    def _get_loader_name(self) -> str:
        """
        Returns the name of the dataset.
        """
        pass

    @staticmethod
    def _infer_number_of_forward_relations(relations: List[str]) -> int:
        """
        Infer n from the documented 2n+1 relation schema.

        Relation files produced by preprocessing contain forward relations,
        generated reverse relations, then a self-loop. Runtime graph building
        expects ``number_of_relations`` to be n, because inverse IDs are
        generated as ``r + n`` and self-loop ID as ``2n``.
        """
        if len(relations) >= 3 and relations[-1] == "self_loop" and (len(relations) - 1) % 2 == 0:
            midpoint = (len(relations) - 1) // 2
            reverse_relations = relations[midpoint:-1]
            if all(relation.startswith(("rev_", "inv_")) for relation in reverse_relations):
                return midpoint

        return len(relations)

    @staticmethod
    def _split_triple_line(line: str, file_path: str) -> tuple[str, str, str] | None:
        line = line.strip()
        if not line:
            return None

        if "\t" in line:
            parts = [part.strip() for part in line.split("\t")]
        else:
            parts = line.split()
        if len(parts) != 3:
            raise ValueError(f"Expected 3 columns in {file_path}, got {len(parts)}: {line!r}")

        head, relation, tail = parts
        return head, relation, tail

    def _register_relation(self, relation: str) -> int:
        if relation in self.relation_to_id_mapping:
            relation_id = self.relation_to_id_mapping[relation]
            if self._uses_full_relation_schema and relation_id >= self.number_of_relations:
                raise ValueError(
                    f"Triple file uses generated relation '{relation}' (id={relation_id}). "
                    "Only forward relations should appear in train/valid/test/background triples."
                )
            return relation_id

        if self._uses_full_relation_schema:
            raise ValueError(
                f"Relation '{relation}' is not present in the forward portion of the 2n+1 relation schema. "
                "Regenerate relations.txt from the raw dataset before training."
            )

        relation_id = self.number_of_relations
        self.relation_to_id_mapping[relation] = relation_id
        self.id_to_relation_mapping[relation_id] = relation
        self.number_of_relations += 1
        self.number_of_relation_ids = self.number_of_relations
        return relation_id

    def get_neighbors(
        self, nodes: np.ndarray, mode: LoaderMode = LoaderMode.TRAIN
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Retrieves the neighbors of the given nodes from the knowledge graph.
        Ensures that the returned node set is unique across (batch_idx, entity_id).
        """
        configs_mapping = {
            LoaderMode.TRAIN: (self.KG, self.subject_offsets, self.sorted_edge_indices),
            LoaderMode.VALID: (self.test_KG, self.test_subject_offsets, self.test_sorted_edge_indices),
            LoaderMode.TEST: (self.test_KG, self.test_subject_offsets, self.test_sorted_edge_indices),
        }

        if mode not in configs_mapping:
            raise ValueError(f"Invalid mode: {mode}.")

        KG, offsets, sorted_indices = configs_mapping[mode]

        # input nodes are [batch_idx, entity_id]
        active_heads = nodes[:, 1]

        # Find edges for all active heads
        starts = offsets[active_heads]
        ends = offsets[active_heads + 1]

        num_neighbors = np.sum(ends - starts)
        if num_neighbors == 0:
            return (
                torch.zeros((0, 2), dtype=torch.long),
                torch.zeros((0, 6), dtype=torch.long),
                torch.zeros((0,), dtype=torch.long),
            )

        # 1. Collect all reachable edges
        neighbor_edge_indices = np.concatenate(
            [sorted_indices[s:e] for s, e in zip(starts, ends, strict=True) if e > s]
        )
        nodes_indices_of_neighbor_edges = np.repeat(nodes[:, 0], ends - starts)

        # assemble raw edges: [batch_idx, head, rel, tail]
        KG_edges = KG[neighbor_edge_indices]
        sampled_neighbors = np.column_stack([nodes_indices_of_neighbor_edges, KG_edges])
        sampled_neighbors = torch.from_numpy(sampled_neighbors).to(torch.long)

        # 2. Identify Unique Nodes in the expansion
        # Every node is identified by: batch_idx * number_of_entities + entity_id
        # We must include BOTH heads and tails to ensure the mapping is consistent
        head_keys = sampled_neighbors[:, 0] * self.number_of_entities + sampled_neighbors[:, 1]
        tail_keys = sampled_neighbors[:, 0] * self.number_of_entities + sampled_neighbors[:, 3]

        all_keys = torch.cat([head_keys, tail_keys])
        unique_keys, inv_indices = torch.unique(all_keys, sorted=True, return_inverse=True)

        # Split inverse indices back to head and tail mappings
        head_index = inv_indices[: len(head_keys)]
        tail_index = inv_indices[len(head_keys) :]

        # Construct the final unique node set [batch_idx, entity_id]
        unique_nodes = torch.stack(
            [unique_keys // self.number_of_entities, unique_keys % self.number_of_entities], dim=1
        )

        # 3. Assemble Edge Tensor with local indices
        # [batch_idx, head, rel, tail, head_local_idx, tail_local_idx]
        final_edges = torch.cat([sampled_neighbors, head_index.unsqueeze(1), tail_index.unsqueeze(1)], dim=1)

        # 4. Find mapping for "Old" nodes (the ones we started from in this step)
        # We need to tell the GNNLayer which of the 'unique_nodes' are actually the
        # nodes from the previous layer.
        old_keys = torch.from_numpy(nodes[:, 0] * self.number_of_entities + nodes[:, 1]).to(torch.long)

        # We can find where old_keys appear in unique_keys efficiently since unique_keys is sorted
        # torch.searchsorted finds the insertion points. Since old_keys is a subset of all_keys,
        # and unique_keys contains all unique elements of all_keys, searchsorted gives the exact indices.
        old_nodes_new_indices = torch.searchsorted(unique_keys, old_keys)

        return unique_nodes, final_edges, old_nodes_new_indices

    def get_neighbors_batched(
        self, nodes: np.ndarray, batch_size: int, mode: LoaderMode = LoaderMode.TRAIN
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError("Batched neighbor retrieval is not implemented yet.")

    def get_batch(
        self, batch_index: np.ndarray, mode: LoaderMode = LoaderMode.TRAIN
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]] | np.ndarray:
        """
        Return a batch of training triples or evaluation queries.
        """
        if mode == LoaderMode.TRAIN:
            return self.train_data[batch_index]

        configs_mapping = {
            LoaderMode.VALID: (self.valid_queries, self.valid_answers),
            LoaderMode.TEST: (self.test_queries, self.test_answers),
        }
        if mode not in configs_mapping:
            raise ValueError(f"Invalid mode: {mode}.")

        queries, answers = configs_mapping[mode]
        batch_queries = queries[batch_index]
        subjects = batch_queries[:, 0]
        relations = batch_queries[:, 1]

        objects = np.zeros((len(subjects), self.number_of_entities), dtype=np.float32)
        number_answers_per_query = []

        for i in range(len(subjects)):
            ans = answers[batch_index[i]]
            objects[i, ans] = 1.0
            number_answers_per_query.append(len(ans))

        return subjects, relations, objects, number_answers_per_query

    def _double_triples(self, triples: np.ndarray) -> np.ndarray:
        """
        Double a set of forward triples by adding their inverses: (h, r, t) -> (t, r+n_rel, h).
        This matches the reference implementation's double_triple(), which can train or evaluate
        on both forward and backward link prediction queries.
        """
        if len(triples) == 0:
            return np.empty((0, 3), dtype=np.int64)
        if np.any(triples[:, 1] >= self.number_of_relations):
            raise ValueError("Only forward triples can be doubled into generated inverse relation IDs.")

        inverses = np.stack([triples[:, 2], triples[:, 1] + self.number_of_relations, triples[:, 0]], axis=1)
        return np.concatenate([triples, inverses], axis=0)

    def _training_triples(self, triples: np.ndarray) -> np.ndarray:
        if self.training_protocol == "forward":
            return triples
        if self.training_protocol == "bidirectional":
            return self._double_triples(triples)
        raise ValueError(f"Unsupported training protocol: {self.training_protocol}")

    def _evaluation_triples(self, triples: np.ndarray) -> np.ndarray:
        if self.evaluation_protocol == "forward":
            return triples
        if self.evaluation_protocol == "bidirectional":
            return self._double_triples(triples)
        raise ValueError(f"Unsupported evaluation protocol: {self.evaluation_protocol}")

    def _add_filter_for_triple(self, head: int, relation: int, tail: int) -> None:
        """Register positives for a forward or generated-inverse query relation."""
        if relation < self.number_of_relations:
            self.filters[(head, relation)].add(tail)
            self.filters[(tail, relation + self.number_of_relations)].add(head)
            return
        if relation < 2 * self.number_of_relations:
            self.filters[(head, relation)].add(tail)
            self.filters[(tail, relation - self.number_of_relations)].add(head)
            return
        if relation == 2 * self.number_of_relations:
            self.filters[(head, relation)].add(tail)
            return
        raise ValueError(f"Relation id {relation} is outside the runtime 2n+1 relation schema.")

    def _rebuild_filters(self) -> None:
        """Build filtered-evaluation positives for forward and inverse queries."""
        self.filters = defaultdict(set)
        for triples in (self.bkg_data, self.train_data, self.valid_data, self.test_data):
            if triples is None or len(triples) == 0:
                continue
            for head_id, relation_id, tail_id in triples:
                self._add_filter_for_triple(int(head_id), int(relation_id), int(tail_id))

    def state_dict(self) -> dict:
        """Capture mutable runtime state needed to resume from the same training split and graph."""
        array_names = (
            "combined_data",
            "bkg_data",
            "train_forward_data",
            "train_data",
            "KG",
            "subject_offsets",
            "sorted_edge_indices",
            "test_KG",
            "test_subject_offsets",
            "test_sorted_edge_indices",
        )
        return {
            "arrays": {
                name: None if getattr(self, name, None) is None else getattr(self, name).copy() for name in array_names
            },
            "filters": {key: list(values) for key, values in self.filters.items()},
        }

    def load_state_dict(self, state: dict | None) -> None:
        """Restore mutable runtime state saved by ``state_dict``."""
        if not state:
            return

        for name, value in (state.get("arrays") or {}).items():
            setattr(self, name, None if value is None else np.array(value, copy=True))

        self.filters = defaultdict(set)
        for key, values in (state.get("filters") or {}).items():
            self.filters[tuple(key)] = set(values)

    def shuffle_train_data(self) -> None:
        """
        Shuffles the combined (BKG + train) forward triples and re-splits
        according to fact_ratio. Background graph triples stay forward-only
        because ``_build_graph`` creates inverse edges at runtime. Training
        queries follow ``training_protocol`` so reference-compatible runs can
        include generated inverse queries without corrupting graph relation IDs.
        """
        if self.combined_data is None:
            raise ValueError("Training data has not been loaded yet.")

        number_of_combined_data = len(self.combined_data)
        random_index = np.random.permutation(number_of_combined_data)
        self.combined_data = self.combined_data[random_index]

        split_index = int(number_of_combined_data * self.fact_ratio)
        self.bkg_data = self.combined_data[:split_index]
        self.train_forward_data = self.combined_data[split_index:]
        self.train_data = self._training_triples(self.train_forward_data)

        if self.enable_remove_1hop_edges:
            logger.info("Removing 1-hop edges from the knowledge graph...")
            self._remove_1hop_edges()

        # Reload the knowledge graph and filters after shuffling.
        logger.info("Reloading knowledge graph after shuffling.")
        self._load_graph(self.bkg_data)
        self._rebuild_filters()

    def _load_triples(self, file_name: str) -> List[List[int, int, int]]:
        """
        Loads triples from a file.

        Args:
            file_name (str): The name of the file to load triples from.
        Returns:
            List[List[int, int, int]]: A list of triples represented as lists of integers.
        """
        triples = []
        file_path = os.path.join(self.data_path, file_name)
        logger.info(f"Loading triples from {file_path}...")

        with open(file_path) as f:
            for line in f:
                triple = self._split_triple_line(line, file_path)
                if triple is None:
                    continue
                head, relation, tail = triple

                if head not in self.entity_to_id_mapping:
                    self.entity_to_id_mapping[head] = self.number_of_entities
                    self.id_to_entity_mapping[self.number_of_entities] = head
                    self.number_of_entities += 1

                if tail not in self.entity_to_id_mapping:
                    self.entity_to_id_mapping[tail] = self.number_of_entities
                    self.id_to_entity_mapping[self.number_of_entities] = tail
                    self.number_of_entities += 1

                head_id = self.entity_to_id_mapping[head]
                relation_id = self._register_relation(relation)
                tail_id = self.entity_to_id_mapping[tail]

                triples.append([head_id, relation_id, tail_id])

        return triples

    def _load_BKG_triples(self) -> List[List[int, int, int]]:
        """
        Loads background triples from the provided list of files.

        Returns:
            List[List[int, int, int]]: A list of background triples represented as lists of integers.
        """
        if self.BKG_list is not None:
            logger.info("Loading background triples from provided list...")
            return self._process_BKG_list()

        logger.warning("No background triple files provided. Returning an empty list.")
        return []

    def _process_BKG_list(self) -> List[List[int, int, int]]:
        """
        Processes the list of background triple files and loads the triples.
        For each file in the BKG_list, if the number of triples exceeds the specified maximum, it randomly samples the
        maximum number of triples.

        Returns:
            List[List[int, int, int]]: A list of background triples represented as lists of integers.
        """
        BKG_triples = []
        for file_name in self.BKG_list:
            file_path = os.path.join(self.data_path, file_name)
            logger.info(f"Loading background triples from {file_path}...")

            triples = []
            with open(file_path) as f:
                for line in f:
                    triple = self._split_triple_line(line, file_path)
                    if triple is None:
                        continue
                    head, relation, tail = triple

                    if head not in self.entity_to_id_mapping:
                        self.entity_to_id_mapping[head] = self.number_of_entities
                        self.id_to_entity_mapping[self.number_of_entities] = head
                        self.number_of_entities += 1

                    if tail not in self.entity_to_id_mapping:
                        self.entity_to_id_mapping[tail] = self.number_of_entities
                        self.id_to_entity_mapping[self.number_of_entities] = tail
                        self.number_of_entities += 1

                    head_id = self.entity_to_id_mapping[head]
                    relation_id = self._register_relation(relation)
                    tail_id = self.entity_to_id_mapping[tail]

                    # logger.debug(f"Loaded background triple: ({head_id}, {relation_id}, {tail_id})")
                    triples.append([head_id, relation_id, tail_id])

            # If the number of triples exceeds the maximum limit, randomly sample the maximum number of triples
            if self.max_BKG_triples != -1 and len(triples) > self.max_BKG_triples:
                triples = random.sample(triples, self.max_BKG_triples)

            BKG_triples.extend(triples)
        return BKG_triples

    def _build_graph(self, triples: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build the training knowledge graph and a CSR-style head-to-edges index.
        """
        logger.info("Constructing knowledge graph with self-loops...")

        # Build synthetic self-loop triples [e, 2r, e]
        entity_ids = np.arange(self.number_of_entities)
        self_loop_relation = np.full(self.number_of_entities, 2 * self.number_of_relations)
        self_loop_triples = np.stack([entity_ids, self_loop_relation, entity_ids], axis=1)

        # Inverse triples [t, r+n_rel, h]
        if len(triples) > 0:
            inverse_triples = np.stack([triples[:, 2], triples[:, 1] + self.number_of_relations, triples[:, 0]], axis=1)
        else:
            inverse_triples = np.empty((0, 3), dtype=np.int64)

        # Combined KG
        KG = np.concatenate([triples, inverse_triples, self_loop_triples], axis=0)
        number_of_edges = len(KG)

        # Build head-to-edges index (CSR-style)
        logger.info("Constructing head-to-edges index...")
        head_entities = KG[:, 0]
        sorted_edge_indices = np.argsort(head_entities)
        sorted_heads = head_entities[sorted_edge_indices]

        counts = np.bincount(sorted_heads, minlength=self.number_of_entities)
        offsets = np.zeros(self.number_of_entities + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)

        logger.info(f"Constructed knowledge graph with {number_of_edges} edges.")
        return KG, offsets, sorted_edge_indices

    def _load_graph(self, triples: np.ndarray) -> None:
        """
        Loads the knowledge graph from the provided triples.
        """
        logger.info("Loading knowledge graph from fact triples...")
        self.KG, self.subject_offsets, self.sorted_edge_indices = self._build_graph(triples)

    def _load_test_graph(self, triples: np.ndarray) -> None:
        """
        Loads the test graph from the provided triples.
        """
        logger.info("Loading test graph from triples...")
        self.test_KG, self.test_subject_offsets, self.test_sorted_edge_indices = self._build_graph(triples)

    def _load_query(self, triples: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Group triples by (head, relation) and return parallel
        query / answer lists used during evaluation.

        Returns:
            queries — list of (head, relation) pairs
            answers — list of np.ndarray, one array of tails per query
        """
        logger.info("Grouping triples by (head, relation) to create queries and answers...")
        query_to_answers: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for head_id, relation_id, tail_id in triples:
            query_to_answers[(int(head_id), int(relation_id))].append(int(tail_id))

        queries = np.array(list(query_to_answers.keys()), dtype=np.int64)
        answers = [np.array(v, dtype=np.int64) for v in query_to_answers.values()]

        logger.info(f"Created {len(queries)} unique queries from {len(triples)} triples.")
        return queries, answers

    def _remove_1hop_edges(self) -> None:
        """
        Removes 1-hop edges from the knowledge graph if the option is enabled.
        """
        train_pairs = set((head, tail) for head, _, tail in self.train_forward_data)
        self_loop_mask = np.array([(head, tail) in train_pairs for head, _, tail in self.bkg_data])
        self.bkg_data = self.bkg_data[~self_loop_mask]


def register_loader(name: str):
    """Decorator that auto-registers a loader subclass."""

    def wrapper(cls):
        LOADER_REGISTRY[name] = cls
        return cls

    return wrapper


def create_loader(config: DataloaderConfig) -> DataLoader:
    cls = LOADER_REGISTRY.get(config.dataset)
    if cls is None:
        raise ValueError(f"Unknown dataset '{config.dataset}'. Available: {list(LOADER_REGISTRY)}")
    return cls(config=config)
