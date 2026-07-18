from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from loguru import logger
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from biodirfuse.cli.provenance import dataset_fingerprints, source_state
from biodirfuse.config.parser import load_config
from biodirfuse.dataloader.base import LoaderMode
from biodirfuse.evaluation.metrics import format_metrics
from biodirfuse.training.seeding import set_global_seed
from biodirfuse.training.trainer import Trainer


def _positive_int(value: int | None, name: str) -> None:
    if value is not None and value < 1:
        raise ValueError(f"{name} must be >= 1 when provided")


def _runtime_limits(args: argparse.Namespace) -> dict[str, int | str | None]:
    return {
        "max_train_batches": args.max_train_batches,
        "train_batch_sampling": "full" if args.max_train_batches is None else args.train_batch_sampling,
        "max_eval_queries": args.max_eval_queries,
        "eval_query_sampling": "full" if args.max_eval_queries is None else args.eval_query_sampling,
    }


def _is_bounded_run(runtime_limits: dict[str, int | str | None]) -> bool:
    return runtime_limits["max_train_batches"] is not None or runtime_limits["max_eval_queries"] is not None


def _source_fingerprint(source_state_payload: dict | None) -> tuple[str | None, str | None, str | None]:
    if not source_state_payload:
        return None, None, None
    return (
        source_state_payload.get("git_commit"),
        source_state_payload.get("git_diff_sha256"),
        source_state_payload.get("git_untracked_sha256"),
    )


def _data_fingerprint_key(data_fingerprints_payload: dict | None) -> tuple:
    if not data_fingerprints_payload:
        return ()
    files = data_fingerprints_payload.get("files") or {}
    return tuple(
        (
            name,
            bool(metadata.get("exists")),
            metadata.get("sha256"),
            metadata.get("size_bytes"),
            metadata.get("rows"),
        )
        for name, metadata in sorted(files.items())
    )


def _train_batch_seed(seed: int, epoch: int, sampling: str, max_train_batches: int | None) -> int | None:
    if max_train_batches is not None and sampling == "random":
        return seed + epoch * 30_001
    return None


def _eval_query_seeds(seed: int, sampling: str, max_eval_queries: int | None) -> tuple[int | None, int | None]:
    if max_eval_queries is not None and sampling == "random":
        return seed + 10_003, seed + 20_003
    return None, None


def _checkpoint_epoch(checkpoint: dict, checkpoint_path: str | None = None) -> int:
    run_state = checkpoint.get("run_state") or {}
    if run_state.get("epoch") is not None:
        return int(run_state["epoch"])

    tag = str(checkpoint.get("tag") or "")
    if tag.startswith("epoch"):
        epoch_text = tag.removeprefix("epoch").split("_", maxsplit=1)[0]
        if epoch_text.isdigit():
            return int(epoch_text)

    if checkpoint_path is not None:
        stem = Path(checkpoint_path).stem
        for part in stem.split("_"):
            if part.startswith("epoch") and part.removeprefix("epoch").isdigit():
                return int(part.removeprefix("epoch"))

    return 0


def _restored_run_state(checkpoint: dict, checkpoint_path: str) -> dict:
    run_state = checkpoint.get("run_state") or {}
    best_checkpoint_path = run_state.get("best_checkpoint_path")
    if checkpoint.get("kind") == "best":
        best_checkpoint_path = checkpoint_path
    return {
        "completed_epoch": _checkpoint_epoch(checkpoint, checkpoint_path),
        "best_val_mrr": float(run_state.get("best_val_mrr", float("-inf"))),
        "best_result_str": run_state.get("best_result_str", ""),
        "best_valid": run_state.get("best_valid"),
        "best_test": run_state.get("best_test"),
        "best_epoch": int(run_state.get("best_epoch") or 0),
        "best_checkpoint_path": best_checkpoint_path,
        "epochs": list(run_state.get("epochs") or []),
        "runtime_limits": run_state.get("runtime_limits"),
    }


def _validate_resume_runtime_limits(
    checkpoint: dict,
    runtime_limits: dict[str, int | str | None],
    checkpoint_path: str,
) -> None:
    checkpoint_runtime_limits = (checkpoint.get("run_state") or {}).get("runtime_limits")
    if checkpoint_runtime_limits is None:
        logger.warning(
            f"Checkpoint {checkpoint_path} has no runtime limit metadata; "
            "bounded/full resume compatibility cannot be verified."
        )
        return
    if checkpoint_runtime_limits != runtime_limits:
        raise ValueError(
            "Checkpoint runtime limits are incompatible with the current run: "
            f"checkpoint={checkpoint_runtime_limits}, current={runtime_limits}. "
            "Resume with the same bounded/full training and evaluation flags, or start a new run."
        )


def _validate_resume_epoch_budget(completed_epoch: int, num_epochs: int) -> None:
    if completed_epoch > num_epochs:
        raise ValueError(
            f"Checkpoint already completed epoch {completed_epoch}, which exceeds requested num_epochs={num_epochs}. "
            f"Resume with --num-epochs >= {completed_epoch}, or start a new run instead."
        )


def _validate_resume_provenance(
    checkpoint: dict,
    current_source_state: dict,
    current_data_fingerprints: dict,
    checkpoint_path: str,
) -> None:
    run_state = checkpoint.get("run_state") or {}
    checkpoint_source_state = run_state.get("source_state")
    checkpoint_data_fingerprints = run_state.get("data_fingerprints")

    if checkpoint_source_state is None:
        logger.warning(
            f"Checkpoint {checkpoint_path} has no source provenance; source compatibility cannot be verified."
        )
    elif _source_fingerprint(checkpoint_source_state) != _source_fingerprint(current_source_state):
        raise ValueError(
            "Checkpoint source provenance is incompatible with the current run. "
            "Resume with the same committed source and dirty/untracked fingerprint, or start a new run."
        )

    if checkpoint_data_fingerprints is None:
        logger.warning(f"Checkpoint {checkpoint_path} has no data fingerprints; data compatibility cannot be verified.")
    elif _data_fingerprint_key(checkpoint_data_fingerprints) != _data_fingerprint_key(current_data_fingerprints):
        raise ValueError(
            "Checkpoint data fingerprints are incompatible with the current run. "
            "Resume with the same dataset files, or start a new run."
        )


def _run_state_snapshot(
    *,
    epoch: int,
    best_val_mrr: float,
    best_result_str: str,
    best_val_metrics: dict | None,
    best_test_metrics: dict | None,
    best_epoch: int,
    best_checkpoint_path: str | None,
    epoch_records: list[dict],
    runtime_limits: dict[str, int | str | None],
    source_state_payload: dict,
    data_fingerprints_payload: dict,
) -> dict:
    return {
        "epoch": epoch,
        "best_val_mrr": best_val_mrr,
        "best_result_str": best_result_str,
        "best_valid": best_val_metrics,
        "best_test": best_test_metrics,
        "best_epoch": best_epoch,
        "best_checkpoint_path": best_checkpoint_path,
        "epochs": epoch_records,
        "runtime_limits": runtime_limits,
        "source_state": source_state_payload,
        "data_fingerprints": data_fingerprints_payload,
    }


def setup_logger(log_file: str = None, log_level: str = "INFO"):
    if log_file is not None:
        logger.add(log_file, level=log_level)
    else:
        logger.remove()
        logger.add(sys.stderr, level=log_level)
    return logger


def _configure_device(config, require_cuda: bool = False) -> None:
    device = config.trainer.device
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(0)
        logger.info("Using device: cuda (GPU 0)")
    elif device == "cuda":
        if require_cuda:
            raise RuntimeError("CUDA was required for this run, but torch.cuda.is_available() is false.")
        logger.warning("CUDA requested but not available. Falling back to CPU.")
        config.trainer.device = "cpu"
        config.trainer.use_amp = False
    elif require_cuda:
        raise ValueError("--require-cuda was set, but trainer.device is not 'cuda'.")
    elif config.trainer.use_amp:
        logger.warning("AMP requested on CPU. Disabling AMP for deterministic CPU execution.")
        config.trainer.use_amp = False
    else:
        logger.info("Using device: cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="BioDirFuse training script")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--seed", type=int, help="Override trainer.seed for this run")
    parser.add_argument("--save-dir", type=str, help="Override trainer.save_dir for this run")
    parser.add_argument("--num-epochs", type=int, help="Override trainer.num_epochs for short pilot runs")
    parser.add_argument("--eval-interval", type=int, help="Override trainer.eval_interval for short pilot runs")
    parser.add_argument(
        "--resume-from", type=str, help="Resume model, optimizer, scheduler, and run state from a checkpoint"
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        help="Train only N batches per epoch. Intended for bounded pilot runs, not paper results.",
    )
    parser.add_argument(
        "--train-batch-sampling",
        choices=("random", "prefix"),
        default="random",
        help="Sampling strategy for --max-train-batches. Random is deterministic from seed and epoch.",
    )
    parser.add_argument(
        "--max-eval-queries",
        type=int,
        help="Evaluate only N validation/test queries. Intended for bounded pilot runs, not paper results.",
    )
    parser.add_argument(
        "--eval-query-sampling",
        choices=("random", "linspace"),
        default="random",
        help="Sampling strategy for --max-eval-queries. Random is deterministic from the run seed.",
    )
    parser.add_argument("--num-threads", type=int, default=8, help="Torch CPU thread count")
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail instead of falling back to CPU when the config requests CUDA.",
    )
    parser.add_argument("--log-to-file", action="store_true", help="Also write logs to a file in the results directory")
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level (DEBUG, INFO, WARNING, ERROR)")
    args = parser.parse_args()

    _positive_int(args.num_epochs, "--num-epochs")
    _positive_int(args.eval_interval, "--eval-interval")
    _positive_int(args.max_train_batches, "--max-train-batches")
    _positive_int(args.max_eval_queries, "--max-eval-queries")
    _positive_int(args.num_threads, "--num-threads")

    # Configure logging level for the console
    setup_logger(log_level=args.log_level)

    # Load and validate config
    config = load_config(args.config)
    if args.seed is not None:
        config.trainer.seed = args.seed
    if args.save_dir is not None:
        config.trainer.save_dir = args.save_dir
    if args.num_epochs is not None:
        config.trainer.num_epochs = args.num_epochs
    if args.eval_interval is not None:
        config.trainer.eval_interval = args.eval_interval
    logger.info(f"Loaded config from {args.config}")

    runtime_limits = _runtime_limits(args)
    if _is_bounded_run(runtime_limits):
        logger.warning(
            "This is a bounded pilot run. Do not use its metrics in paper tables; "
            "summarize_runs rejects bounded run summaries by default."
        )
    start_source_state = source_state()
    data_provenance = dataset_fingerprints(config.data_loader)

    # Seed
    seed = config.trainer.seed
    set_global_seed(seed)
    torch.set_num_threads(args.num_threads)
    logger.info(f"Random seed: {seed}")

    # Device
    _configure_device(config, require_cuda=args.require_cuda)

    # Build trainer (builds loader + model internally)
    trainer = Trainer(
        data_loader_config=config.data_loader,
        model_config=config.model,
        config=config.trainer,
    )

    # Move model to device
    trainer.model = trainer.model.to(config.trainer.device)

    resumed_from_checkpoint = None
    restored_state = None
    if args.resume_from is not None:
        resumed_from_checkpoint = str(Path(args.resume_from))
        checkpoint = trainer.load_checkpoint(resumed_from_checkpoint)
        _validate_resume_runtime_limits(checkpoint, runtime_limits, resumed_from_checkpoint)
        _validate_resume_provenance(checkpoint, start_source_state, data_provenance, resumed_from_checkpoint)
        restored_state = _restored_run_state(checkpoint, resumed_from_checkpoint)
        logger.info(
            f"Resuming from epoch {restored_state['completed_epoch']} with best_epoch={restored_state['best_epoch']}"
        )

    # TensorBoard writer — logs go alongside checkpoints
    tb_log_dir = f"{trainer.save_dir}/tensorboard"
    writer = SummaryWriter(log_dir=tb_log_dir)
    logger.info(f"TensorBoard logs → {tb_log_dir}")

    resolved_config_path = Path(trainer.save_dir) / "resolved_config.json"
    resolved_config_path.write_text(json.dumps(config.model_dump(mode="json"), indent=2), encoding="utf-8")
    logger.info(f"Resolved config snapshot → {resolved_config_path}")

    # File logging
    if args.log_to_file:
        log_path = f"{trainer.save_dir}/train.log"
        setup_logger(log_file=log_path, log_level=args.log_level)
        logger.info(f"File logging enabled → {log_path}")

    # Log hyperparameters to TensorBoard
    hparams = {
        "dataset": config.data_loader.dataset,
        "training_protocol": config.data_loader.training_protocol,
        "evaluation_protocol": config.data_loader.evaluation_protocol,
        "hidden_dim": config.model.hidden_dimension,
        "attn_dim": config.model.attention_dimension,
        "num_layers": config.model.number_of_layers,
        "topk": config.model.number_of_nodes_topk,
        "gate": config.model.gate,
        "lr": config.trainer.learning_rate,
        "batch_size": config.trainer.batch_size,
        "optimizer": config.trainer.optimizer,
        "seed": config.trainer.seed,
        "dropout": config.model.dropout,
        "tau": config.model.tau,
        "use_gated_fusion": config.model.use_gated_fusion,
        "refinement_cell": config.model.refinement_cell,
        "use_dqap": config.model.use_dqap,
        "max_train_batches": runtime_limits["max_train_batches"],
        "train_batch_sampling": runtime_limits["train_batch_sampling"],
        "max_eval_queries": runtime_limits["max_eval_queries"],
        "eval_query_sampling": runtime_limits["eval_query_sampling"],
    }
    writer.add_text("config/hyperparameters", str(hparams), global_step=0)

    # Training loop
    num_epochs = config.trainer.num_epochs
    eval_interval = config.trainer.eval_interval
    min_val_mrr = config.trainer.min_val_mrr
    best_val_mrr = float("-inf")
    best_result_str = ""
    best_val_metrics = None
    best_test_metrics = None
    best_epoch = 0
    epoch_records = []
    resume_best_checkpoint_path = None
    start_epoch = 1
    if restored_state is not None:
        start_epoch = restored_state["completed_epoch"] + 1
        _validate_resume_epoch_budget(restored_state["completed_epoch"], num_epochs)
        best_val_mrr = restored_state["best_val_mrr"]
        best_result_str = restored_state["best_result_str"]
        best_val_metrics = restored_state["best_valid"]
        best_test_metrics = restored_state["best_test"]
        best_epoch = restored_state["best_epoch"]
        epoch_records = restored_state["epochs"]
        resume_best_checkpoint_path = restored_state["best_checkpoint_path"]

    if start_epoch > num_epochs:
        logger.warning(
            f"Checkpoint already completed epoch {start_epoch - 1}; requested num_epochs={num_epochs}. "
            "No additional training epochs will run."
        )

    logger.info(f"Starting training from epoch {start_epoch} through {num_epochs}...")

    for epoch_number in tqdm(range(start_epoch, num_epochs + 1), desc="Training", leave=False, position=0):
        logger.info(f"[Epoch {epoch_number}/{num_epochs}]")

        # Train
        train_seed = _train_batch_seed(
            seed=seed,
            epoch=epoch_number,
            sampling=args.train_batch_sampling,
            max_train_batches=args.max_train_batches,
        )
        epoch_loss = trainer.train(max_batches=args.max_train_batches, batch_seed=train_seed)

        # ── TensorBoard: training loss ──
        number_of_train_triples = len(trainer.data_loader.train_data)
        number_of_batches = number_of_train_triples // config.trainer.batch_size + (
            number_of_train_triples % config.trainer.batch_size > 0
        )
        processed_batches = (
            min(args.max_train_batches, number_of_batches) if args.max_train_batches else number_of_batches
        )
        average_loss = epoch_loss / processed_batches
        writer.add_scalar("Train/Loss", average_loss, epoch_number)
        writer.add_scalar("Train/LearningRate", trainer.scheduler.get_last_lr()[0], epoch_number)

        # Evaluate
        if epoch_number % eval_interval == 0:
            valid_query_seed, test_query_seed = _eval_query_seeds(
                seed=seed,
                sampling=args.eval_query_sampling,
                max_eval_queries=args.max_eval_queries,
            )
            val_metrics = trainer.evaluate(
                mode=LoaderMode.VALID,
                max_queries=args.max_eval_queries,
                query_seed=valid_query_seed,
            )
            test_metrics = trainer.evaluate(
                mode=LoaderMode.TEST,
                max_queries=args.max_eval_queries,
                query_seed=test_query_seed,
            )

            val_mrr = val_metrics["mrr"]
            test_mrr = test_metrics["mrr"]
            epoch_records.append(
                {
                    "epoch": epoch_number,
                    "loss_sum": epoch_loss,
                    "average_loss": average_loss,
                    "valid": val_metrics,
                    "test": test_metrics,
                }
            )

            # ── TensorBoard: validation metrics ──
            writer.add_scalar("Val/MRR", val_mrr, epoch_number)
            writer.add_scalar("Val/Hits@1", val_metrics["h1"], epoch_number)
            writer.add_scalar("Val/Hits@3", val_metrics["h3"], epoch_number)
            writer.add_scalar("Val/Hits@10", val_metrics["h10"], epoch_number)
            writer.add_scalar("Val/Hits@50", val_metrics["h50"], epoch_number)
            writer.add_scalar("Val/MAP@1", val_metrics["map_1"], epoch_number)
            writer.add_scalar("Val/MAP@3", val_metrics["map_3"], epoch_number)
            writer.add_scalar("Val/MAP@10", val_metrics["map_10"], epoch_number)
            writer.add_scalar("Val/MAP@50", val_metrics["map_50"], epoch_number)

            # ── TensorBoard: test metrics ──
            writer.add_scalar("Test/MRR", test_mrr, epoch_number)
            writer.add_scalar("Test/Hits@1", test_metrics["h1"], epoch_number)
            writer.add_scalar("Test/Hits@3", test_metrics["h3"], epoch_number)
            writer.add_scalar("Test/Hits@10", test_metrics["h10"], epoch_number)
            writer.add_scalar("Test/Hits@50", test_metrics["h50"], epoch_number)
            writer.add_scalar("Test/MAP@1", test_metrics["map_1"], epoch_number)
            writer.add_scalar("Test/MAP@3", test_metrics["map_3"], epoch_number)
            writer.add_scalar("Test/MAP@10", test_metrics["map_10"], epoch_number)
            writer.add_scalar("Test/MAP@50", test_metrics["map_50"], epoch_number)

            # ── Pretty Console Logging ──
            pretty_table, log_str = format_metrics(
                val_metrics=val_metrics,
                test_metrics=test_metrics,
                title=f"Evaluation Results (Epoch {epoch_number})",
            )
            logger.info(f"\n{pretty_table}")
            logger.info(log_str)
            result_str = log_str

            # Track the best validation epoch regardless of threshold.  The
            # threshold is only a historical checkpointing convention; paper
            # reporting should still expose the best validation-selected epoch.
            if val_mrr > best_val_mrr:
                best_val_mrr = val_mrr
                best_result_str = result_str
                best_val_metrics = val_metrics
                best_test_metrics = test_metrics
                best_epoch = epoch_number
                tag = f"epoch{epoch_number}_vMRR{val_mrr:.4f}_tMRR{test_mrr:.4f}"
                best_state = _run_state_snapshot(
                    epoch=epoch_number,
                    best_val_mrr=best_val_mrr,
                    best_result_str=best_result_str,
                    best_val_metrics=best_val_metrics,
                    best_test_metrics=best_test_metrics,
                    best_epoch=best_epoch,
                    best_checkpoint_path=trainer.best_checkpoint_path or resume_best_checkpoint_path,
                    epoch_records=epoch_records,
                    runtime_limits=runtime_limits,
                    source_state_payload=start_source_state,
                    data_fingerprints_payload=data_provenance,
                )
                trainer.save_checkpoint(tag=tag, kind="best", extra_state=best_state)
                if val_mrr < min_val_mrr:
                    logger.warning(
                        f"New best at epoch {epoch_number} is below min_val_mrr={min_val_mrr:.4f}: {best_result_str}"
                    )
                else:
                    logger.info(f"New best at epoch {epoch_number}: {best_result_str}")

        # Save latest checkpoint
        latest_state = _run_state_snapshot(
            epoch=epoch_number,
            best_val_mrr=best_val_mrr,
            best_result_str=best_result_str,
            best_val_metrics=best_val_metrics,
            best_test_metrics=best_test_metrics,
            best_epoch=best_epoch,
            best_checkpoint_path=trainer.best_checkpoint_path or resume_best_checkpoint_path,
            epoch_records=epoch_records,
            runtime_limits=runtime_limits,
            source_state_payload=start_source_state,
            data_fingerprints_payload=data_provenance,
        )
        trainer.save_checkpoint(tag=f"epoch{epoch_number}", kind="latest", extra_state=latest_state)

    # Close TensorBoard writer
    writer.close()

    # Cleanup
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info(f"Training complete. Total time: {trainer.total_train_time:.2f}s")
    if best_result_str:
        final_table, _ = format_metrics(
            val_metrics=best_val_metrics,
            test_metrics=best_test_metrics,
            title=f"Best Results (Epoch {best_epoch})",
        )
        logger.info(f"Best results summary: {best_result_str}")
        logger.info(f"\n{final_table}")
    else:
        logger.warning("No evaluation was run; no validation-selected best result is available.")

    run_summary = {
        "config_path": args.config,
        "save_dir": trainer.save_dir,
        "resolved_config_path": str(resolved_config_path),
        "resumed_from_checkpoint": resumed_from_checkpoint,
        "best_checkpoint_path": trainer.best_checkpoint_path or resume_best_checkpoint_path,
        "latest_checkpoint_path": trainer.latest_checkpoint_path or resumed_from_checkpoint,
        "best_epoch": best_epoch if best_result_str else None,
        "best_valid": best_val_metrics,
        "best_test": best_test_metrics,
        "epochs": epoch_records,
        "total_train_time": trainer.total_train_time,
        "runtime_limits": runtime_limits,
        "bounded_run": _is_bounded_run(runtime_limits),
        "source_state": start_source_state,
        "source_state_at_end": source_state(),
        "data_fingerprints": data_provenance,
    }
    summary_path = Path(trainer.save_dir) / "run_summary.json"
    summary_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    logger.info(f"Run summary → {summary_path}")

    logger.info(f"Run `tensorboard --logdir {tb_log_dir}` to view training curves.")


if __name__ == "__main__":
    main()
