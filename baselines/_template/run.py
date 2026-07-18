"""Standalone KGE/GNN baseline runner for the BioDirFuse comparison table.

One bundle == one model (fixed in ``config.yaml``). PyKEEN handles *training only*;
*evaluation* runs through the vendored ``metrics.py`` (byte-identical to
``src/biodirfuse/evaluation/metrics.py``) so the reported MRR / Hits@k / MAP@k are
directly comparable to BioDirFuse's own rows.

Usage (via ``uv run``, see run.sh):
    python run.py --dataset umls
    python run.py --all
    python run.py --dataset disgenet --dim 200 --epochs 200 --seed 2024
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml
from kge_data import DATASET_DIRS, BaselineData, load_baseline_data
from metrics import compute_performance, compute_ranks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("baseline")

HERE = Path(__file__).resolve().parent

# Output CSV column order — must match report/csv/*_result.csv so baseline rows drop
# straight next to BioDirFuse's.
CSV_COLUMNS = [
    "Method", "Module", "Config", "Split",
    "MRR", "H@1", "H@3", "H@10", "H@50",
    "MAP@1", "MAP@3", "MAP@10", "MAP@50",
]
# Maps compute_performance() keys -> CSV metric columns.
METRIC_KEYS = {
    "mrr": "MRR", "h1": "H@1", "h3": "H@3", "h10": "H@10", "h50": "H@50",
    "map_1": "MAP@1", "map_3": "MAP@3", "map_10": "MAP@10", "map_50": "MAP@50",
}
# Models tagged as GNN in the Module column (all others default to KGE).
GNN_MODELS = {"compgcn", "rgcn"}


def load_config() -> dict:
    with open(HERE / "config.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_hparams(config: dict, dataset: str, overrides: Dict[str, object]) -> dict:
    """Merge defaults <- recipes[model] <- per-dataset overrides <- CLI overrides."""
    model_name = config["model"]
    params = dict(config.get("defaults", {}))
    recipe = (config.get("recipes", {}) or {}).get(model_name)
    if recipe is None:
        raise ValueError(f"config.yaml has no recipe for model '{model_name}'.")
    params.update(recipe)
    params.update(config.get("datasets", {}).get(dataset, {}) or {})
    for key, value in overrides.items():
        if value is not None:
            params[key] = value
    return params


def train_model(data: BaselineData, model_name: str, params: dict, device: str):
    """Train ``model_name`` on ``data`` with PyKEEN. Returns the trained model.

    PyKEEN is used for training + early stopping only; its evaluator output is
    discarded — we re-score through the vendored metrics below. The training recipe
    (loop / loss / regularizer / negatives) comes from config.yaml's per-model entry.
    """
    from pykeen.pipeline import pipeline

    # Best-effort: register any bundle-local custom PyKEEN models (e.g. CPN3) so they
    # resolve by name in config.yaml. Bundles without custom_models.py just skip this.
    try:
        import custom_models  # noqa: F401
    except ImportError:
        pass

    training_loop = str(params.get("training_loop", "slcwa")).lower()

    early = params.get("early_stopping", {}) or {}
    # Early stopping needs a non-empty validation set; skip it (train full epochs) if
    # validation is empty so PyKEEN's stopper can't divide by zero.
    if data.validation.num_triples == 0:
        logger.warning("Validation set is empty; disabling early stopping (training full epochs).")
        early = {}
    stopper = "early" if early else None
    stopper_kwargs = None
    if stopper:
        stopper_kwargs = {
            "frequency": int(early.get("frequency", 25)),
            "patience": int(early.get("patience", 6)),
            "relative_delta": float(early.get("relative_delta", 0.0005)),
            "metric": early.get("metric", "inverse_harmonic_mean_rank"),
        }

    training_kwargs = {
        "num_epochs": int(params["epochs"]),
        "batch_size": int(params["batch_size"]),
        "use_tqdm_batch": False,
    }

    pipeline_kwargs = dict(
        training=data.training,
        validation=data.validation,
        testing=data.validation,  # required by the API; its metrics are ignored
        model=model_name,
        # embedding_dim plus any extra per-model constructor kwargs from the recipe
        # (e.g. CPN3's regularizer/regularizer_kwargs, which its __init__ consumes).
        model_kwargs={"embedding_dim": int(params["dim"]), **(params.get("model_kwargs") or {})},
        training_loop=training_loop,
        optimizer=params.get("optimizer", "Adam"),
        optimizer_kwargs={"lr": float(params["lr"])},
        loss=params.get("loss"),
        stopper=stopper,
        stopper_kwargs=stopper_kwargs,
        random_seed=int(params["seed"]),
        device=device,
        evaluation_fallback=True,
        # PyKEEN's built-in eval (early-stopping + final) is NOT used for reported
        # metrics (we re-score via the vendored metrics), but it still runs and, on
        # big datasets, its default auto-batch can spike to >16 GB and OOM the GPU
        # when several models eval concurrently. Cap it small — memory-safe, and eval
        # speed is irrelevant since we discard these numbers.
        evaluator_kwargs={"batch_size": int(params.get("pykeen_eval_batch_size", 256))},
    )
    if params.get("loss_kwargs"):
        pipeline_kwargs["loss_kwargs"] = params["loss_kwargs"]
    if params.get("regularizer"):
        pipeline_kwargs["regularizer"] = params["regularizer"]
        if params.get("regularizer_kwargs"):
            pipeline_kwargs["regularizer_kwargs"] = params["regularizer_kwargs"]

    if training_loop == "slcwa":
        pipeline_kwargs["negative_sampler"] = "basic"
        pipeline_kwargs["negative_sampler_kwargs"] = {
            "num_negs_per_pos": int(params.get("num_negs_per_pos", 1))
        }
    else:  # lcwa
        if params.get("label_smoothing") is not None:
            training_kwargs["label_smoothing"] = float(params["label_smoothing"])
    pipeline_kwargs["training_kwargs"] = training_kwargs

    logger.info(
        "Training %s | loop=%s loss=%s opt=%s lr=%s dim=%s epochs=%s batch=%s seed=%s device=%s",
        model_name, training_loop, params.get("loss"), params.get("optimizer", "Adam"),
        params.get("lr"), params.get("dim"), params.get("epochs"),
        params.get("batch_size"), params.get("seed"), device,
    )

    result = pipeline(**pipeline_kwargs)
    return result.model


def evaluate(data: BaselineData, model, eval_batch_size: int) -> Dict[str, float]:
    """Score every candidate tail per (h, r) query and rank via the vendored metrics.

    Mirrors ``Trainer.evaluate``: batched, filtered (train+valid+test), min-rank.
    """
    import torch

    if len(data.queries) == 0:
        raise ValueError("No test queries to evaluate (empty test split?).")

    model.eval()
    device = next(model.parameters()).device
    num_entities = data.num_entities

    all_ranks: List[float] = []
    all_num_answers: List[int] = []

    n_queries = len(data.queries)
    n_batches = (n_queries + eval_batch_size - 1) // eval_batch_size

    with torch.no_grad():
        for b in range(n_batches):
            start = b * eval_batch_size
            end = min(start + eval_batch_size, n_queries)
            batch = data.queries[start:end]  # (bs, 2) -> (head, relation)

            hr = torch.from_numpy(np.ascontiguousarray(batch)).to(torch.long).to(device)
            scores = model.predict_t(hr).detach().cpu().numpy()  # (bs, num_entities)
            if not np.isfinite(scores).all():
                raise RuntimeError(
                    "Model produced non-finite scores (training diverged to NaN/Inf). "
                    "Refusing to write a bogus results row; retune lr/regularizer."
                )

            labels = np.zeros((len(batch), num_entities), dtype=np.float32)
            filters = np.zeros((len(batch), num_entities), dtype=np.float32)
            for i, (head, relation) in enumerate(batch):
                ans = data.answers[start + i]
                labels[i, ans] = 1.0
                known = data.filters.get((int(head), int(relation)))
                if known is not None and len(known):
                    filters[i, known] = 1.0
                all_num_answers.append(len(ans))

            ranks = compute_ranks(scores=scores, labels=labels, filters=filters)
            all_ranks.extend(ranks)

    metrics = compute_performance(ranks=np.array(all_ranks), number_answers_per_query=all_num_answers)
    if not all(np.isfinite(v) for v in metrics.values()):
        raise RuntimeError(f"Non-finite metric produced: {metrics}. Refusing to write a bogus results row.")
    return metrics


def make_row(model_name: str, dataset: str, params: dict, metrics: Dict[str, float]) -> Dict[str, str]:
    config_str = (
        f"dim={params['dim']},loop={params.get('training_loop', 'slcwa')},"
        f"loss={params.get('loss')},lr={params['lr']},epochs={params['epochs']},seed={params['seed']}"
    )
    row = {
        # method_label lets a bundle report a paper-facing name (e.g. CP -> "CP-N3")
        # while the PyKEEN model / filename stays the resolver name.
        "Method": params.get("method_label", model_name),
        "Module": "GNN" if model_name.lower() in GNN_MODELS else "KGE",
        "Config": config_str,
        # Split is the train/valid/test indicator, NOT the dataset (the dataset is the
        # filename `{dataset}_result.csv`). report/csv consumers keep only "Test" rows
        # (scripts/figures/make_figures.py, make_supp_tables.py filter on this), so a
        # baseline row MUST say "Test" or it is silently dropped from the paper tables.
        "Split": "Test",
    }
    for key, col in METRIC_KEYS.items():
        row[col] = f"{metrics[key]:.4f}"
    return row


def write_csv(row: Dict[str, str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerow(row)


def run_one(dataset: str, config: dict, overrides: Dict[str, object]) -> Dict[str, str]:
    model_name = config["model"]
    params = resolve_hparams(config, dataset, overrides)
    device = params.get("device", "cuda")

    logger.info("=== %s on %s ===", model_name, dataset)
    data = load_baseline_data(
        dataset,
        data_root=HERE / "data",
        create_inverse_triples=bool(params.get("create_inverse_triples", False)),
        seed=int(params["seed"]),
    )
    vs = data.vocab_stats
    logger.info(
        "Loaded %s: %d entities, %d relations | train=%d + bkg=%d (pool=%d), valid=%d, test=%d | test queries=%d",
        dataset, vs.n_entities, vs.n_relations, vs.n_train_triples, vs.n_bkg_triples,
        vs.n_train_triples + vs.n_bkg_triples, vs.n_valid_triples, vs.n_test_triples, len(data.queries),
    )

    model = train_model(data, model_name, params, device)
    metrics = evaluate(data, model, int(params.get("eval_batch_size", 128)))

    logger.info(
        "%s/%s  MRR=%.4f H@1=%.4f H@3=%.4f H@10=%.4f H@50=%.4f "
        "MAP@1=%.4f MAP@3=%.4f MAP@10=%.4f MAP@50=%.4f",
        model_name, dataset, metrics["mrr"], metrics["h1"], metrics["h3"],
        metrics["h10"], metrics["h50"], metrics["map_1"], metrics["map_3"],
        metrics["map_10"], metrics["map_50"],
    )

    row = make_row(model_name, dataset, params, metrics)
    # dim + seed in the filename so a sweep (e.g. dim=200 then dim=32) doesn't overwrite.
    out_path = HERE / "results" / f"{model_name.lower()}_{dataset}_dim{params['dim']}_seed{params['seed']}.csv"
    write_csv(row, out_path)
    logger.info("Wrote %s", out_path)
    return row


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KGE/GNN baseline runner (one model per bundle).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", choices=sorted(DATASET_DIRS), help="Single dataset to run.")
    group.add_argument("--all", action="store_true", help="Run all four datasets.")
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    parser.add_argument("--device", default=None, help="cuda | cpu (default from config).")
    return parser.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    config = load_config()
    overrides = {
        "dim": args.dim,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "device": args.device,
    }
    datasets = sorted(DATASET_DIRS) if args.all else [args.dataset]
    for dataset in datasets:
        run_one(dataset, config, overrides)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
