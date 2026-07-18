from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from loguru import logger

import biodirfuse.training.trainer as trainer_module
from biodirfuse.config.parser import load_config
from biodirfuse.dataloader.base import LoaderMode
from biodirfuse.training.seeding import set_global_seed


@dataclass(frozen=True)
class EpochSmokeResult:
    config_path: str
    dataset: str
    training_protocol: str
    evaluation_protocol: str
    seed: int
    epoch: int
    loss_sum: float
    train_seconds: float
    eval_seconds: float
    valid_mrr: float
    valid_h1: float
    valid_h10: float
    test_mrr: float
    test_h1: float
    test_h10: float
    max_eval_queries: int | None = None
    max_train_batches: int | None = None
    eval_query_sampling: str = "full"
    train_batch_sampling: str = "full"


@dataclass(frozen=True)
class SmokeSummary:
    config_path: str
    dataset: str
    training_protocol: str
    evaluation_protocol: str
    epoch: int
    seeds: list[int]
    n: int
    loss_sum_mean: float
    loss_sum_std: float
    valid_mrr_mean: float
    valid_mrr_std: float
    valid_h1_mean: float
    valid_h1_std: float
    valid_h10_mean: float
    valid_h10_std: float
    test_mrr_mean: float
    test_mrr_std: float
    test_h1_mean: float
    test_h1_std: float
    test_h10_mean: float
    test_h10_std: float
    max_eval_queries: int | None = None
    max_train_batches: int | None = None
    eval_query_sampling: str = "full"
    train_batch_sampling: str = "full"


@dataclass(frozen=True)
class ComparisonKey:
    dataset: str
    data_path: str
    max_bkg_triples: int
    fact_ratio: float
    enable_remove_1hop_edges: bool
    training_protocol: str
    evaluation_protocol: str
    bkg_list: tuple[str, ...]
    hidden_dimension: int
    attention_dimension: int
    relation_embedding_dimension: int
    number_of_layers: int
    number_of_nodes_topk: int
    number_of_edges_topk: int
    tau: float
    dropout: float
    activation_function: str
    gate: str
    lambda_score: float
    use_n3_regularization: bool
    regularization_weight: float
    initial_size: float
    learning_rate: float
    decay_rate: float
    weight_decay: float
    batch_size: int
    eval_batch_size: int
    optimizer: str
    scheduler: str
    use_amp: bool


def _plain_iterable(iterable, *args, **kwargs):
    return iterable


def _prepare_config(config_path: str, seed: int | None, save_dir: str, force_cpu: bool, disable_amp: bool):
    config = load_config(config_path)
    config.trainer.save_dir = save_dir
    if seed is not None:
        config.trainer.seed = seed
    if disable_amp:
        config.trainer.use_amp = False
    if force_cpu:
        config.trainer.device = "cpu"
    elif config.trainer.device == "cuda" and not torch.cuda.is_available():
        config.trainer.device = "cpu"
    return config


def comparison_key(config_path: str) -> ComparisonKey:
    config = load_config(config_path)
    data_loader = config.data_loader
    model = config.model
    trainer = config.trainer
    return ComparisonKey(
        dataset=data_loader.dataset,
        data_path=data_loader.data_path,
        max_bkg_triples=data_loader.max_BKG_triples,
        fact_ratio=data_loader.fact_ratio,
        enable_remove_1hop_edges=data_loader.enable_remove_1hop_edges,
        training_protocol=data_loader.training_protocol,
        evaluation_protocol=data_loader.evaluation_protocol,
        bkg_list=tuple(data_loader.BKG_list or ()),
        hidden_dimension=model.hidden_dimension,
        attention_dimension=model.attention_dimension,
        relation_embedding_dimension=model.relation_embedding_dimension,
        number_of_layers=model.number_of_layers,
        number_of_nodes_topk=model.number_of_nodes_topk,
        number_of_edges_topk=model.number_of_edges_topk,
        tau=model.tau,
        dropout=model.dropout,
        activation_function=model.activation_function,
        gate=model.gate,
        lambda_score=model.Lambda,
        use_n3_regularization=model.use_n3_regularization,
        regularization_weight=model.regularization_weight,
        initial_size=model.initial_size,
        learning_rate=trainer.learning_rate,
        decay_rate=trainer.decay_rate,
        weight_decay=trainer.weight_decay,
        batch_size=trainer.batch_size,
        eval_batch_size=trainer.eval_batch_size,
        optimizer=trainer.optimizer,
        scheduler=trainer.scheduler,
        use_amp=trainer.use_amp,
    )


def assert_comparable_configs(config_paths: list[str]) -> None:
    if len(config_paths) <= 1:
        return

    reference_path = config_paths[0]
    reference_key = comparison_key(reference_path)
    mismatches = []
    for config_path in config_paths[1:]:
        key = comparison_key(config_path)
        if key != reference_key:
            mismatches.append((config_path, key))

    if not mismatches:
        return

    mismatch_lines = [f"reference {reference_path}: {reference_key}"]
    mismatch_lines.extend(f"mismatch {config_path}: {key}" for config_path, key in mismatches)
    raise ValueError(
        "Smoke configs are not comparable; use matching dataset/split/protocol settings. " + "; ".join(mismatch_lines)
    )


def run_smoke(
    config_path: str,
    epochs: int,
    seed: int | None = None,
    save_dir: str = "/tmp/biodirfuse_training_smoke",
    force_cpu: bool = False,
    disable_amp: bool = True,
    max_eval_queries: int | None = None,
    max_train_batches: int | None = None,
    eval_query_sampling: str = "random",
    train_batch_sampling: str = "random",
) -> list[EpochSmokeResult]:
    config = _prepare_config(config_path, seed, save_dir, force_cpu, disable_amp)
    set_global_seed(config.trainer.seed)

    trainer = trainer_module.Trainer(config.data_loader, config.model, config.trainer)
    trainer.model = trainer.model.to(config.trainer.device)

    results: list[EpochSmokeResult] = []
    for epoch in range(1, epochs + 1):
        train_start = time.time()
        if max_train_batches is None:
            batch_seed = None
            batch_sampling_label = "full"
        elif train_batch_sampling == "random":
            batch_seed = config.trainer.seed + epoch * 30_001
            batch_sampling_label = "random"
        elif train_batch_sampling == "prefix":
            batch_seed = None
            batch_sampling_label = "prefix"
        else:
            raise ValueError(f"Unknown train batch sampling mode: {train_batch_sampling}")

        loss_sum = trainer.train(max_batches=max_train_batches, batch_seed=batch_seed)
        train_seconds = time.time() - train_start

        eval_start = time.time()
        if max_eval_queries is None:
            valid_query_seed = None
            test_query_seed = None
            sampling_label = "full"
        elif eval_query_sampling == "random":
            valid_query_seed = config.trainer.seed + 10_003
            test_query_seed = config.trainer.seed + 20_003
            sampling_label = "random"
        elif eval_query_sampling == "linspace":
            valid_query_seed = None
            test_query_seed = None
            sampling_label = "linspace"
        else:
            raise ValueError(f"Unknown eval query sampling mode: {eval_query_sampling}")

        valid_metrics = trainer.evaluate(LoaderMode.VALID, max_queries=max_eval_queries, query_seed=valid_query_seed)
        test_metrics = trainer.evaluate(LoaderMode.TEST, max_queries=max_eval_queries, query_seed=test_query_seed)
        eval_seconds = time.time() - eval_start

        results.append(
            EpochSmokeResult(
                config_path=config_path,
                dataset=config.data_loader.dataset,
                training_protocol=config.data_loader.training_protocol,
                evaluation_protocol=config.data_loader.evaluation_protocol,
                seed=config.trainer.seed,
                epoch=epoch,
                loss_sum=float(loss_sum),
                train_seconds=train_seconds,
                eval_seconds=eval_seconds,
                valid_mrr=valid_metrics["mrr"],
                valid_h1=valid_metrics["h1"],
                valid_h10=valid_metrics["h10"],
                test_mrr=test_metrics["mrr"],
                test_h1=test_metrics["h1"],
                test_h10=test_metrics["h10"],
                max_eval_queries=max_eval_queries,
                max_train_batches=max_train_batches,
                eval_query_sampling=sampling_label,
                train_batch_sampling=batch_sampling_label,
            )
        )
    return results


def _print_result(result: EpochSmokeResult) -> None:
    print(
        f"config={result.config_path} dataset={result.dataset} train_protocol={result.training_protocol} "
        f"eval_protocol={result.evaluation_protocol} max_train_batches={result.max_train_batches} "
        f"train_batch_sampling={result.train_batch_sampling} "
        f"max_eval_queries={result.max_eval_queries} eval_query_sampling={result.eval_query_sampling} "
        f"seed={result.seed} epoch={result.epoch} loss_sum={result.loss_sum:.4f} "
        f"train_sec={result.train_seconds:.2f} eval_sec={result.eval_seconds:.2f} "
        f"valid_mrr={result.valid_mrr:.6f} valid_h1={result.valid_h1:.6f} valid_h10={result.valid_h10:.6f} "
        f"test_mrr={result.test_mrr:.6f} test_h1={result.test_h1:.6f} test_h10={result.test_h10:.6f}",
        flush=True,
    )


def _mean_std(results: list[EpochSmokeResult], metric: str) -> tuple[float, float]:
    values = np.array([getattr(result, metric) for result in results], dtype=np.float64)
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return float(np.mean(values)), std


def summarize_results(results: list[EpochSmokeResult]) -> list[SmokeSummary]:
    grouped: dict[tuple[str, int, int | None, int | None, str, str], list[EpochSmokeResult]] = {}
    for result in results:
        grouped.setdefault(
            (
                result.config_path,
                result.epoch,
                result.max_eval_queries,
                result.max_train_batches,
                result.eval_query_sampling,
                result.train_batch_sampling,
            ),
            [],
        ).append(result)

    summaries: list[SmokeSummary] = []
    sorted_groups = sorted(
        grouped.items(),
        key=lambda item: (
            item[0][0],
            item[0][1],
            -1 if item[0][2] is None else item[0][2],
            -1 if item[0][3] is None else item[0][3],
        ),
    )
    for (
        config_path,
        epoch,
        max_eval_queries,
        max_train_batches,
        eval_query_sampling,
        train_batch_sampling,
    ), group in sorted_groups:
        seeds = sorted(result.seed for result in group)
        loss_sum_mean, loss_sum_std = _mean_std(group, "loss_sum")
        valid_mrr_mean, valid_mrr_std = _mean_std(group, "valid_mrr")
        valid_h1_mean, valid_h1_std = _mean_std(group, "valid_h1")
        valid_h10_mean, valid_h10_std = _mean_std(group, "valid_h10")
        test_mrr_mean, test_mrr_std = _mean_std(group, "test_mrr")
        test_h1_mean, test_h1_std = _mean_std(group, "test_h1")
        test_h10_mean, test_h10_std = _mean_std(group, "test_h10")
        first = group[0]
        summaries.append(
            SmokeSummary(
                config_path=config_path,
                dataset=first.dataset,
                training_protocol=first.training_protocol,
                evaluation_protocol=first.evaluation_protocol,
                epoch=epoch,
                seeds=seeds,
                n=len(group),
                loss_sum_mean=loss_sum_mean,
                loss_sum_std=loss_sum_std,
                valid_mrr_mean=valid_mrr_mean,
                valid_mrr_std=valid_mrr_std,
                valid_h1_mean=valid_h1_mean,
                valid_h1_std=valid_h1_std,
                valid_h10_mean=valid_h10_mean,
                valid_h10_std=valid_h10_std,
                test_mrr_mean=test_mrr_mean,
                test_mrr_std=test_mrr_std,
                test_h1_mean=test_h1_mean,
                test_h1_std=test_h1_std,
                test_h10_mean=test_h10_mean,
                test_h10_std=test_h10_std,
                max_eval_queries=max_eval_queries,
                max_train_batches=max_train_batches,
                eval_query_sampling=eval_query_sampling,
                train_batch_sampling=train_batch_sampling,
            )
        )
    return summaries


def _print_summary(summary: SmokeSummary) -> None:
    seeds = ",".join(str(seed) for seed in summary.seeds)
    print(
        f"summary config={summary.config_path} dataset={summary.dataset} "
        f"train_protocol={summary.training_protocol} eval_protocol={summary.evaluation_protocol} "
        f"max_train_batches={summary.max_train_batches} train_batch_sampling={summary.train_batch_sampling} "
        f"max_eval_queries={summary.max_eval_queries} "
        f"eval_query_sampling={summary.eval_query_sampling} "
        f"epoch={summary.epoch} seeds={seeds} n={summary.n} "
        f"valid_mrr={summary.valid_mrr_mean:.6f}+/-{summary.valid_mrr_std:.6f} "
        f"valid_h1={summary.valid_h1_mean:.6f}+/-{summary.valid_h1_std:.6f} "
        f"valid_h10={summary.valid_h10_mean:.6f}+/-{summary.valid_h10_std:.6f} "
        f"test_mrr={summary.test_mrr_mean:.6f}+/-{summary.test_mrr_std:.6f} "
        f"test_h1={summary.test_h1_mean:.6f}+/-{summary.test_h1_std:.6f} "
        f"test_h10={summary.test_h10_mean:.6f}+/-{summary.test_h10_std:.6f}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run compact training smoke checks for KG completion configs.")
    parser.add_argument("--config", action="append", required=True, help="Path to a pipeline YAML config. Repeatable.")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs per config/seed.")
    parser.add_argument("--seed", action="append", type=int, help="Override seed. Repeatable; defaults to config seed.")
    parser.add_argument("--save-dir", default="/tmp/biodirfuse_training_smoke", help="Temporary Trainer save directory.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if the config requests CUDA.")
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Keep AMP enabled from the config. Disabled by default for smoke reproducibility.",
    )
    parser.add_argument("--num-threads", type=int, default=8, help="Torch CPU thread count.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of compact text lines.")
    parser.add_argument("--summary", action="store_true", help="Print per-config mean/std summaries across seeds.")
    parser.add_argument(
        "--max-eval-queries",
        type=int,
        help="Evaluate a deterministic subset of validation/test queries for fast smoke checks.",
    )
    parser.add_argument(
        "--eval-query-sampling",
        choices=("random", "linspace"),
        default="random",
        help="Sampling strategy for --max-eval-queries. Random is deterministic from the training seed.",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        help="Train only N batches of each epoch for fast smoke checks.",
    )
    parser.add_argument(
        "--train-batch-sampling",
        choices=("random", "prefix"),
        default="random",
        help="Sampling strategy for --max-train-batches. Random is deterministic from seed and epoch.",
    )
    parser.add_argument(
        "--require-comparable",
        action="store_true",
        help="Fail before training if repeated configs use different dataset, split, background, or protocol settings.",
    )
    parser.add_argument("--verbose", action="store_true", help="Keep trainer logs and tqdm progress bars enabled.")
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.max_eval_queries is not None and args.max_eval_queries < 1:
        raise ValueError("--max-eval-queries must be >= 1 when provided")
    if args.max_train_batches is not None and args.max_train_batches < 1:
        raise ValueError("--max-train-batches must be >= 1 when provided")

    if args.require_comparable:
        assert_comparable_configs(args.config)

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.num_threads)
    if not args.verbose:
        logger.remove()
        trainer_module.tqdm = _plain_iterable

    all_results: list[EpochSmokeResult] = []
    seeds = args.seed or [None]
    for config_path in args.config:
        for seed in seeds:
            results = run_smoke(
                config_path=config_path,
                epochs=args.epochs,
                seed=seed,
                save_dir=args.save_dir,
                force_cpu=args.cpu,
                disable_amp=not args.amp,
                max_eval_queries=args.max_eval_queries,
                max_train_batches=args.max_train_batches,
                eval_query_sampling=args.eval_query_sampling,
                train_batch_sampling=args.train_batch_sampling,
            )
            all_results.extend(results)
            if not args.json:
                for result in results:
                    _print_result(result)

    summaries = summarize_results(all_results) if args.summary else []
    if args.json:
        payload = {"results": [asdict(result) for result in all_results]}
        if args.summary:
            payload["summaries"] = [asdict(summary) for summary in summaries]
        print(json.dumps(payload, indent=2))
    else:
        for summary in summaries:
            _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
