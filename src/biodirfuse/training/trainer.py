from __future__ import annotations

import os
import random
import tempfile
import time
from collections.abc import Mapping
from datetime import datetime
from typing import Dict, List, Literal

import numpy as np
import torch
from loguru import logger
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.optim import Adagrad, Adam
from torch.optim.lr_scheduler import ExponentialLR
from tqdm import tqdm

from biodirfuse.config.schema import DataloaderConfig, ModelConfig, TrainerConfig
from biodirfuse.dataloader.base import LoaderMode, create_loader
from biodirfuse.evaluation.metrics import compute_performance, compute_ranks
from biodirfuse.models.gnn import GNNModel
from biodirfuse.training.loss import compute_loss

RESUME_TRAINER_CONFIG_EXCLUDE = {"save_dir", "num_epochs", "device", "use_amp"}


class Trainer:
    def __init__(self, data_loader_config: DataloaderConfig, model_config: ModelConfig, config: TrainerConfig):
        self.data_loader_config = data_loader_config
        self.model_config = model_config
        self.data_loader = create_loader(data_loader_config)
        self.model = GNNModel(config=self.model_config, data_loader=self.data_loader)
        self.config = config

        self.learning_rate = config.learning_rate
        self.decay_rate = config.decay_rate
        self.weight_decay = config.weight_decay
        self.batch_size = config.batch_size
        self.eval_batch_size = config.eval_batch_size
        self.use_amp = config.use_amp
        self.save_dir = config.save_dir
        self.device = config.device
        self.min_val_mrr = config.min_val_mrr
        self.num_epochs = config.num_epochs
        self.eval_interval = config.eval_interval
        self.seed = config.seed

        # Optimizer
        if self.config.optimizer == "Adam":
            self.optimizer = Adam(
                self.model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer == "Adagrad":
            self.optimizer = Adagrad(
                self.model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

        # Learning rate Scheduler
        if self.config.scheduler == "exp":
            self.scheduler = ExponentialLR(self.optimizer, gamma=self.config.decay_rate)
        else:
            raise ValueError(f"Unknown scheduler: {self.config.scheduler}")

        # Scaler
        self.scaler = GradScaler(enabled=self.config.use_amp)

        # Checkpoint
        self._best_checkpoint_path: str | None = None
        self._latest_checkpoint_path: str | None = None

        # Duration
        self._total_train_time = 0.0

        directory_path = os.path.join(self.save_dir, self.data_loader_config.dataset)
        os.makedirs(directory_path, exist_ok=True)
        prefix = "experiment"
        if self.model_config.use_gated_fusion:
            prefix += "_gfusion"
        if self.model_config.refinement_cell != "LSTMCell":
            prefix += f"_{self.model_config.refinement_cell.lower()}"
        if self.model_config.use_dqap:
            prefix += "_dqap"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix += f"_{timestamp}"
        sub_directory_path = os.path.join(directory_path, prefix)
        os.makedirs(sub_directory_path, exist_ok=True)
        self.save_dir = sub_directory_path

        # Log config
        data_loader_config_str = f"""
        Data loader initialized with config:
            Dataset: {self.data_loader_config.dataset}
            Data path: {self.data_loader_config.data_path}
            Max BKG triples: {self.data_loader_config.max_BKG_triples}
            Fact ratio: {self.data_loader_config.fact_ratio}
            Enable remove 1hop edges: {self.data_loader_config.enable_remove_1hop_edges}
            Training protocol: {self.data_loader_config.training_protocol}
            Evaluation protocol: {self.data_loader_config.evaluation_protocol}
            BKG list: {self.data_loader_config.BKG_list}
        """
        model_config_str = f"""
        Model initialized with config:
            Hidden_dimension: {self.model_config.hidden_dimension}
            Attention_dimension: {self.model_config.attention_dimension}
            Relation_embedding_dimension: {self.model_config.relation_embedding_dimension}
            Number_of_layers: {self.model_config.number_of_layers}
            Number_of_nodes_topk: {self.model_config.number_of_nodes_topk}
            Number_of_edges_topk: {self.model_config.number_of_edges_topk}
            Tau: {self.model_config.tau}
            Dropout: {self.model_config.dropout}
            Activation_function: {self.model_config.activation_function}
            Gate: {self.model_config.gate}
            Lambda: {self.model_config.Lambda}
            Use_gated_fusion: {self.model_config.use_gated_fusion}
            Refinement_cell: {self.model_config.refinement_cell}
            Use_dqap: {self.model_config.use_dqap}
            Use_n3_regularization: {self.model_config.use_n3_regularization}
            Regularization_weight: {self.model_config.regularization_weight}
            Initial_size: {self.model_config.initial_size}
        """
        config_str = f"""
        Trainer initialized with config:
            Learning_rate: {self.learning_rate}
            Decay_rate: {self.decay_rate}
            Weight_decay: {self.weight_decay}
            Batch_size: {self.batch_size}
            Eval_batch_size: {self.eval_batch_size}
            Optimizer: {self.optimizer}
            Scheduler: {self.scheduler}
            Use_amp: {self.use_amp}
            Save_dir: {self.save_dir}
            Device: {self.device}
            Min_val_mrr: {self.min_val_mrr}
            Num_epochs: {self.num_epochs}
            Eval_interval: {self.eval_interval}
            Seed: {self.seed}
        """
        logger.info(data_loader_config_str)
        logger.info(model_config_str)
        logger.info(config_str)

    @staticmethod
    def _select_batch_indices(
        number_of_batches: int, max_batches: int | None = None, batch_seed: int | None = None
    ) -> np.ndarray:
        if max_batches is not None and max_batches < 1:
            raise ValueError("max_batches must be >= 1 when provided")

        number_of_selected_batches = (
            min(max_batches, number_of_batches) if max_batches is not None else number_of_batches
        )
        if number_of_selected_batches == number_of_batches:
            return np.arange(number_of_batches, dtype=np.int64)

        if batch_seed is not None:
            rng = np.random.default_rng(batch_seed)
            return rng.choice(number_of_batches, size=number_of_selected_batches, replace=False).astype(np.int64)

        return np.arange(number_of_selected_batches, dtype=np.int64)

    def train(self, max_batches: int | None = None, batch_seed: int | None = None) -> float:
        """
        Run one training epoch, optionally bounded to a deterministic subset of batches for smoke checks.

        Args:
            max_batches: Optional number of batches to train for smoke checks.
            batch_seed: Optional RNG seed for deterministic random batch sampling. If omitted,
                bounded training uses the first ``max_batches`` batches.
        Returns:
            float: The summed loss over processed batches.
        """
        logger.info("Starting training epoch...")
        self.model.train()
        epoch_loss = 0.0
        start_time = time.time()

        number_of_train = len(self.data_loader.train_data)
        batch_size = self.batch_size
        number_of_batches = number_of_train // batch_size + (number_of_train % batch_size > 0)
        selected_batch_indices = self._select_batch_indices(number_of_batches, max_batches, batch_seed)

        for batch_id in tqdm(selected_batch_indices, desc="[Training batches]", position=1, leave=False):
            start = int(batch_id) * batch_size
            end = min(start + batch_size, number_of_train)
            batch_index = np.arange(start, end)

            batch_triples = self.data_loader.get_batch(batch_index=batch_index, mode=LoaderMode.TRAIN)
            subjects = torch.from_numpy(batch_triples[:, 0]).to(self.device, non_blocking=True)
            relations = torch.from_numpy(batch_triples[:, 1]).to(self.device, non_blocking=True)
            targets = torch.from_numpy(batch_triples[:, 2]).to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=self.device, enabled=self.use_amp):
                scores, regularization_loss = self.model(subjects, relations, mode=LoaderMode.TRAIN)
                loss = compute_loss(scores, targets, regularization_loss)

            self.scaler.scale(loss).backward()

            # Gradient clipping and NaN replacement
            self.scaler.unscale_(self.optimizer)
            for p in self.model.parameters():
                if p.grad is not None:
                    torch.nan_to_num_(p.grad, nan=0.0)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Keep the stochastic training stream stable while sanitizing any
            # NaN parameter values produced by the optimizer step.
            self._replace_nan_parameters(self.model.parameters())

            epoch_loss += loss.item()

        end_time = time.time()
        self._total_train_time += end_time - start_time
        self.scheduler.step()
        self.data_loader.shuffle_train_data()

        average_loss = epoch_loss / len(selected_batch_indices) if len(selected_batch_indices) else 0.0
        logger.info(
            f"Training epoch completed in {end_time - start_time:.2f} seconds. Average loss: {average_loss:.4f}"
        )

        return epoch_loss

    @staticmethod
    def _replace_nan_parameters(parameters, count_replaced: bool = False) -> int:
        """
        Replace NaN parameter values with small random values.

        Returns:
            int: Number of NaN values replaced when ``count_replaced`` is true, otherwise 0.
        """
        parameters = list(parameters)
        replaced = 0
        cuda_device_ids = sorted(
            {
                p.device.index if p.device.index is not None else torch.cuda.current_device()
                for p in parameters
                if p.device.type == "cuda"
            }
        )
        # Random replacements must not perturb dropout or Gumbel sampling in
        # later batches. This preserves the stream without synchronizing on
        # every finite parameter during normal training.
        with torch.random.fork_rng(devices=cuda_device_ids, enabled=True), torch.no_grad():
            for p in parameters:
                nan_mask = torch.isnan(p)
                if count_replaced:
                    replaced += int(nan_mask.sum().item())
                p.copy_(torch.where(nan_mask, torch.rand_like(p) * 1e-3, p))
        return replaced

    @staticmethod
    def _select_query_indices(
        number_of_queries: int, max_queries: int | None = None, query_seed: int | None = None
    ) -> np.ndarray:
        if max_queries is not None and max_queries < 1:
            raise ValueError("max_queries must be >= 1 when provided")

        number_of_selected_queries = (
            min(max_queries, number_of_queries) if max_queries is not None else number_of_queries
        )
        if number_of_selected_queries == number_of_queries:
            return np.arange(number_of_queries, dtype=np.int64)

        if query_seed is not None:
            rng = np.random.default_rng(query_seed)
            return np.sort(rng.choice(number_of_queries, size=number_of_selected_queries, replace=False)).astype(
                np.int64
            )

        return np.linspace(0, number_of_queries - 1, number_of_selected_queries, dtype=np.int64)

    def evaluate(
        self,
        mode: LoaderMode = LoaderMode.VALID,
        max_queries: int | None = None,
        query_seed: int | None = None,
    ) -> Dict[str, float]:
        """
        Evaluate the model on the given mode.

        Args:
            mode: LoaderMode.VALID or LoaderMode.TEST
            max_queries: Optional deterministic subset size for smoke checks.
            query_seed: Optional RNG seed for deterministic random query sampling. If omitted,
                bounded evaluation uses an evenly spaced deterministic subset.
        Returns:
            Dict[str, float]: Dictionary containing the evaluation metrics.
        """
        logger.info(f"Starting evaluation on {mode} mode...")
        self.model.eval()
        start_time = time.time()

        config_mapping = {
            LoaderMode.VALID: len(self.data_loader.valid_queries),
            LoaderMode.TEST: len(self.data_loader.test_queries),
        }
        number_of_queries = config_mapping[mode]
        selected_indices = self._select_query_indices(number_of_queries, max_queries, query_seed)
        number_of_selected_queries = len(selected_indices)
        batch_size = self.eval_batch_size
        number_of_batches = number_of_selected_queries // batch_size + (number_of_selected_queries % batch_size > 0)
        all_ranks: List[int] = []
        all_number_of_answers: List[int] = []

        with torch.no_grad():
            for i in tqdm(range(number_of_batches), desc=f"[{mode.value.upper()}]", position=1, leave=False):
                start = i * batch_size
                end = min(start + batch_size, number_of_selected_queries)
                batch_index = selected_indices[start:end]

                subjects, relations, objects, number_answers_per_query = self.data_loader.get_batch(
                    batch_index=batch_index, mode=mode
                )
                all_number_of_answers.extend(number_answers_per_query)

                subjects_t = torch.from_numpy(subjects).to(self.device, non_blocking=True)
                relations_t = torch.from_numpy(relations).to(self.device, non_blocking=True)

                scores, _ = self.model(subjects_t, relations_t, mode=mode)
                scores = scores.data.cpu().numpy()  # (batch_size, n_ent)

                filters = self._build_filters(
                    subjects=subjects, relations=relations, number_of_entities=objects.shape[1]
                )

                ranks = compute_ranks(scores=scores, labels=objects, filters=filters)
                all_ranks.extend(ranks)

        metrics = compute_performance(ranks=np.array(all_ranks), number_answers_per_query=all_number_of_answers)
        elapsed = time.time() - start_time
        logger.debug(
            f"[{mode.value.upper()}] MRR={metrics['mrr']:.4f}  "
            f"H@1={metrics['h1']:.4f}  H@3={metrics['h3']:.4f}  H@10={metrics['h10']:.4f}  "
            f"H@50={metrics['h50']:.4f}  "
            f"MAP@1={metrics['map_1']:.4f}  MAP@3={metrics['map_3']:.4f}  MAP@10={metrics['map_10']:.4f}  "
            f"MAP@50={metrics['map_50']:.4f}  "
            f"inference_time={elapsed:.2f}s"
        )

        return metrics

    def _build_filters(self, subjects: np.ndarray, relations: np.ndarray, number_of_entities: int) -> np.ndarray:
        """
        Build the one-hot filter matrix for a batch of queries.

        Args:
            subjects (np.ndarray): Array of subjects.
            relations (np.ndarray): Array of relations.
            number_of_entities (int): Number of entities.
        Returns:
            np.ndarray: Array of filters.
        """
        filters = np.zeros((len(subjects), number_of_entities), dtype=np.float32)
        for i, (subject, relation) in enumerate(zip(subjects, relations, strict=True)):
            known_tails = self.data_loader.filters.get((subject, relation), [])
            if known_tails:
                filters[i, list(known_tails)] = 1.0
        return filters

    @staticmethod
    def _compare_config_dicts(
        current: Mapping,
        checkpoint: Mapping,
        *,
        path: str,
        excluded_keys: set[str] | None = None,
    ) -> list[str]:
        excluded_keys = excluded_keys or set()
        mismatches: list[str] = []
        keys = (set(current) | set(checkpoint)) - excluded_keys
        for key in sorted(keys):
            current_value = current.get(key)
            checkpoint_value = checkpoint.get(key)
            child_path = f"{path}.{key}"
            if isinstance(current_value, Mapping) and isinstance(checkpoint_value, Mapping):
                mismatches.extend(
                    Trainer._compare_config_dicts(
                        current_value,
                        checkpoint_value,
                        path=child_path,
                        excluded_keys=excluded_keys,
                    )
                )
            elif current_value != checkpoint_value:
                mismatches.append(f"{child_path}: current={current_value!r}, checkpoint={checkpoint_value!r}")
        return mismatches

    def _validate_checkpoint_config(self, checkpoint: dict, path: str) -> None:
        checkpoint_configs = {
            "data_loader_config": self.data_loader_config.model_dump(),
            "model_config": self.model_config.model_dump(),
            "trainer_config": self.config.model_dump(),
        }
        missing = [name for name in checkpoint_configs if name not in checkpoint]
        if missing:
            logger.warning(
                f"Checkpoint {path} is missing config metadata {missing}; resume compatibility cannot be verified."
            )
            return

        mismatches = []
        mismatches.extend(
            self._compare_config_dicts(
                checkpoint_configs["data_loader_config"],
                checkpoint["data_loader_config"],
                path="data_loader_config",
            )
        )
        mismatches.extend(
            self._compare_config_dicts(
                checkpoint_configs["model_config"],
                checkpoint["model_config"],
                path="model_config",
            )
        )
        mismatches.extend(
            self._compare_config_dicts(
                checkpoint_configs["trainer_config"],
                checkpoint["trainer_config"],
                path="trainer_config",
                excluded_keys=RESUME_TRAINER_CONFIG_EXCLUDE,
            )
        )
        if mismatches:
            joined = "; ".join(mismatches)
            raise ValueError(f"Checkpoint config is incompatible with the current run: {joined}")

    @staticmethod
    def _rng_state_dict() -> dict:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.random.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    @staticmethod
    def _restore_rng_state(state: dict | None) -> None:
        if not state:
            logger.warning("Checkpoint has no RNG state; resumed run may not exactly match uninterrupted training.")
            return

        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch_state = state["torch"]
        if isinstance(torch_state, torch.Tensor):
            torch_state = torch_state.detach().cpu().to(torch.uint8)
        else:
            torch_state = torch.ByteTensor(torch_state)
        torch.random.set_rng_state(torch_state)
        if torch.cuda.is_available() and state.get("cuda") is not None:
            cuda_states = []
            for cuda_state in state["cuda"]:
                if isinstance(cuda_state, torch.Tensor):
                    cuda_states.append(cuda_state.detach().cpu().to(torch.uint8))
                else:
                    cuda_states.append(torch.ByteTensor(cuda_state))
            torch.cuda.set_rng_state_all(cuda_states)

    @staticmethod
    def _atomic_torch_save(payload: dict, path: str) -> None:
        directory = os.path.dirname(path) or "."
        file_name = os.path.basename(path)
        fd, temporary_path = tempfile.mkstemp(prefix=f".{file_name}.", suffix=".tmp", dir=directory)
        os.close(fd)
        try:
            torch.save(payload, temporary_path)
            os.replace(temporary_path, path)
        except Exception:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)
            raise

    def save_checkpoint(self, tag: str, kind: Literal["best", "latest"], extra_state: dict | None = None):
        """
        Save a checkpoint to disk.

        Args:
            tag (str): human-readable string included in the filename
            kind (Literal["best", "latest"]): 'best' or 'latest'
        """
        file_name = f"{kind}_{tag}.pt"

        path = os.path.join(self.save_dir, file_name)

        run_state = dict(extra_state or {})
        if kind == "best":
            run_state["best_checkpoint_path"] = path

        checkpoint_payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "tag": tag,
            "kind": kind,
            "checkpoint_path": path,
            "data_loader_config": self.data_loader_config.model_dump(),
            "model_config": self.model_config.model_dump(),
            "trainer_config": self.config.model_dump(),
            "total_train_time": self._total_train_time,
            "run_state": run_state,
            "data_loader_state": self.data_loader.state_dict(),
            "rng_state": self._rng_state_dict(),
        }
        self._atomic_torch_save(checkpoint_payload, path)

        logger.info(f"Saved {kind} checkpoint → {path}")

        # Delete the old checkpoint of the same kind
        old_path = self._best_checkpoint_path if kind == "best" else self._latest_checkpoint_path
        if old_path and os.path.exists(old_path) and old_path != path:
            os.remove(old_path)
            logger.debug(f"Removed old {kind} checkpoint: {old_path}")

        # Update the checkpoint path
        if kind == "best":
            self._best_checkpoint_path = path
        else:
            self._latest_checkpoint_path = path

        return path

    def load_checkpoint(self, path: str) -> dict:
        """
        Load a checkpoint from disk.

        Args:
            path (str): The path to the checkpoint.
        """
        logger.info(f"Loading checkpoint from {path}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=torch.device(self.device), weights_only=False)
        self._validate_checkpoint_config(checkpoint, path)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        try:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except (ValueError, KeyError) as e:
            logger.warning(f"Could not load optimizer state: {e}. Skipping.")

        try:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        except (ValueError, KeyError) as e:
            logger.warning(f"Could not load scheduler state: {e}. Skipping.")

        try:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        except (ValueError, KeyError) as e:
            logger.warning(f"Could not load scaler state: {e}. Skipping.")

        self._total_train_time = float(checkpoint.get("total_train_time", self._total_train_time))
        self.data_loader.load_state_dict(checkpoint.get("data_loader_state"))
        if "data_loader_state" not in checkpoint:
            logger.warning(
                "Checkpoint has no data loader state; resumed run may not exactly match uninterrupted training."
            )
        self._restore_rng_state(checkpoint.get("rng_state"))
        logger.info(f"Checkpoint loaded. Tag: {checkpoint.get('tag', 'unknown')}")
        return checkpoint

    @property
    def total_train_time(self) -> float:
        """Cumulative wall-clock training time in seconds."""
        return self._total_train_time

    @property
    def best_checkpoint_path(self) -> str | None:
        """Path to the current best checkpoint, or None if not yet saved."""
        return self._best_checkpoint_path

    @property
    def latest_checkpoint_path(self) -> str | None:
        """Path to the current latest checkpoint, or None if not yet saved."""
        return self._latest_checkpoint_path
