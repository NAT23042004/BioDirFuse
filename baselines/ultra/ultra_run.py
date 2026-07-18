"""ULTRA baseline runner with BioDirFuse-parity evaluation.

ULTRA (Galkin et al., ICLR'24) is used for *inference / fine-tuning only*; the
reported metrics come from the VENDORED ``metrics.py`` (byte-identical to
``src/biodirfuse/evaluation/metrics.py``) — tail-only, filtered (train∪bkg∪valid∪test),
min-rank, with MAP@k — exactly like the PyKEEN bundles' ``run.py::evaluate``. We pull
ULTRA's per-(h,r) all-tail score matrix (``all_negative`` + ``model``) and rank it
ourselves, ignoring ULTRA's own evaluator.

    python ultra_run.py --dataset umls                 # zero-shot (from ultra_4g)
    python ultra_run.py --all                          # zero-shot, all 4
    python ultra_run.py --all --finetune 10            # fine-tune 10 epochs, then eval
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ULTRA"))

import torch  # noqa: E402
from metrics import compute_performance, compute_ranks  # noqa: E402  (vendored)
from ultra_adapter import load_dataset  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ultra")

CSV_COLUMNS = [
    "Method", "Module", "Config", "Split",
    "MRR", "H@1", "H@3", "H@10", "H@50", "MAP@1", "MAP@3", "MAP@10", "MAP@50",
]
METRIC_KEYS = {
    "mrr": "MRR", "h1": "H@1", "h3": "H@3", "h10": "H@10", "h50": "H@50",
    "map_1": "MAP@1", "map_3": "MAP@3", "map_10": "MAP@10", "map_50": "MAP@50",
}
# ULTRA's transductive inference architecture (matches the pretrained ultra_Ng ckpts).
_MODEL_DIMS = dict(input_dim=64, hidden_dims=[64] * 6, message_func="distmult",
                   aggregate_func="sum", short_cut=True, layer_norm=True)


def build_model(ckpt_path: Path, device: str):
    from ultra.models import Ultra

    # Ultra.__init__ does cfg.pop("class"); pass fresh dicts so repeated builds are safe.
    model = Ultra(
        rel_model_cfg={"class": "RelNBFNet", **_MODEL_DIMS},
        entity_model_cfg={"class": "EntityNBFNet", **_MODEL_DIMS},
    )
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(device)


def _prepare_test_graph(dataset, device: str):
    """dataset[2] = test Data (train-graph message passing + test target edges)."""
    from ultra import tasks

    test_data = dataset[2].to(device)
    # relation_graph is attached by the pre_transform; a nested Data may not follow
    # .to(device) — move or rebuild it defensively.
    rg = getattr(test_data, "relation_graph", None)
    if rg is None:
        test_data = tasks.build_relation_graph(test_data)
    else:
        test_data.relation_graph = rg.to(device)
    return test_data


def _group(edge_index: torch.Tensor, edge_type: torch.Tensor) -> Dict[Tuple[int, int], List[int]]:
    """(h, r) -> list of tails, from a split's forward target edges."""
    h = edge_index[0].tolist()
    t = edge_index[1].tolist()
    r = edge_type.tolist()
    out: Dict[Tuple[int, int], List[int]] = {}
    for hi, ti, ri in zip(h, t, r, strict=False):
        out.setdefault((hi, ri), []).append(ti)
    return out


def evaluate(model, dataset, test_data, device: str, eval_batch: int) -> Dict[str, float]:
    """Score all tails per (h, r) test query via ULTRA, rank via vendored metrics."""
    from ultra import tasks

    num_nodes = test_data.num_nodes
    # queries/answers from the test split; filters from train∪valid∪test target edges
    # (train target = train∪bkg pool, staged by prepare_data.py) -> Req 2 filtered set.
    answers = _group(test_data.target_edge_index, test_data.target_edge_type)
    filt: Dict[Tuple[int, int], set] = {}
    for d in (dataset[0], dataset[1], dataset[2]):
        for (h, r), tails in _group(d.target_edge_index, d.target_edge_type).items():
            filt.setdefault((h, r), set()).update(tails)

    queries = list(answers.keys())
    logger.info("Eval: %d nodes, %d test queries", num_nodes, len(queries))

    all_ranks: List[float] = []
    all_num_answers: List[int] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(queries), eval_batch):
            chunk = queries[start:start + eval_batch]
            # batch rows are [head, tail, relation]; tail is a dummy (all_negative sweeps it)
            batch = torch.tensor([[h, 0, r] for (h, r) in chunk], dtype=torch.long, device=device)
            t_batch, _ = tasks.all_negative(test_data, batch)         # (B, num_nodes, 3)
            scores = model(test_data, t_batch)                        # (B, num_nodes)
            assert scores.shape == (len(chunk), num_nodes), (scores.shape, len(chunk), num_nodes)
            scores = scores.detach().cpu().numpy()
            if not np.isfinite(scores).all():
                raise RuntimeError("ULTRA produced non-finite scores; refusing to write a bogus row.")

            labels = np.zeros((len(chunk), num_nodes), dtype=np.float32)
            filters = np.zeros((len(chunk), num_nodes), dtype=np.float32)
            for i, key in enumerate(chunk):
                ans = answers[key]
                labels[i, ans] = 1.0
                known = filt.get(key)
                if known:
                    filters[i, list(known)] = 1.0
                all_num_answers.append(len(ans))
            all_ranks.extend(compute_ranks(scores=scores, labels=labels, filters=filters))

    metrics = compute_performance(ranks=np.array(all_ranks), number_answers_per_query=all_num_answers)
    if not all(np.isfinite(v) for v in metrics.values()):
        raise RuntimeError(f"Non-finite metric: {metrics}")
    return metrics


def finetune(model, dataset, device: str, epochs: int, seed: int, batch_per_epoch: int,
             batch_size: int = 8, num_negative: int = 256, lr: float = 5e-4) -> None:
    """Minimal single-GPU port of ULTRA's train loop (strict negatives + adversarial BCE).

    ``batch_per_epoch`` caps steps/epoch (as ULTRA's ``bpe``) so fine-tuning the large
    graphs stays bounded — the checkpoint is already pretrained, so a few thousand steps
    of adaptation suffice.
    """
    from itertools import islice

    import torch.nn.functional as F
    from torch.utils import data as torch_data
    from ultra import tasks

    torch.manual_seed(seed)
    train_data = dataset[0].to(device)
    if getattr(train_data, "relation_graph", None) is not None:
        train_data.relation_graph = train_data.relation_graph.to(device)
    triplets = torch.cat([train_data.target_edge_index, train_data.target_edge_type.unsqueeze(0)]).t()
    loader = torch_data.DataLoader(triplets, batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        losses = []
        for batch in islice(loader, batch_per_epoch):
            batch = batch.to(device)
            batch = tasks.negative_sampling(train_data, batch, num_negative, strict=True)
            pred = model(train_data, batch)
            target = torch.zeros_like(pred)
            target[:, 0] = 1
            loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
            neg_weight = torch.ones_like(pred)
            with torch.no_grad():
                neg_weight[:, 1:] = F.softmax(pred[:, 1:] / 1.0, dim=-1)  # adversarial_temperature=1
            loss = ((loss * neg_weight).sum(dim=-1) / neg_weight.sum(dim=-1)).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(loss.item())
        logger.info("finetune epoch %d/%d  bce=%.4f", epoch + 1, epochs, sum(losses) / max(len(losses), 1))


def write_csv(dataset: str, method: str, config: str, metrics: Dict[str, float], tag: str, seed: int) -> None:
    row = {"Method": method, "Module": "Foundation", "Config": config, "Split": "Test"}
    for k, col in METRIC_KEYS.items():
        row[col] = f"{metrics[k]:.4f}"
    out = HERE / "results" / f"{tag}_{dataset}_dim64_seed{seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerow(row)
    logger.info("Wrote %s", out)


def run_one(dataset: str, ckpt: Path, finetune_epochs: int, seed: int, eval_batch: int,
            device: str, bpe: int) -> None:
    logger.info("=== ULTRA on %s (%s) ===", dataset, "finetune" if finetune_epochs else "zero-shot")
    ds = load_dataset(dataset)
    model = build_model(ckpt, device)
    if finetune_epochs > 0:
        finetune(model, ds, device, finetune_epochs, seed, bpe)
    test_data = _prepare_test_graph(ds, device)
    metrics = evaluate(model, ds, test_data, device, eval_batch)
    logger.info(
        "ULTRA/%s  MRR=%.4f H@1=%.4f H@3=%.4f H@10=%.4f H@50=%.4f MAP@10=%.4f",
        dataset, metrics["mrr"], metrics["h1"], metrics["h3"], metrics["h10"], metrics["h50"], metrics["map_10"],
    )
    if finetune_epochs > 0:
        write_csv(dataset, "ULTRA (ft)", f"ckpt={ckpt.name},ft_epochs={finetune_epochs},seed={seed}",
                  metrics, "ultra-ft", seed)
    else:
        write_csv(dataset, "ULTRA (0-shot)", f"ckpt={ckpt.name},zero-shot,seed={seed}",
                  metrics, "ultra-zeroshot", seed)


def main() -> None:
    ap = argparse.ArgumentParser(description="ULTRA baseline with BioDirFuse-parity eval.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset", choices=["umls", "disgenet", "stitch", "pharmgkb"])
    g.add_argument("--all", action="store_true")
    ap.add_argument("--ckpt", type=Path, default=HERE / "ULTRA" / "ckpts" / "ultra_4g.pth")
    ap.add_argument("--finetune", type=int, default=0, help="fine-tune epochs (0 = zero-shot)")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--eval-batch", type=int, default=32, help="test queries scored per batch")
    ap.add_argument("--bpe", type=int, default=1000, help="fine-tune steps per epoch (batch_per_epoch cap)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    datasets = ["disgenet", "pharmgkb", "stitch", "umls"] if args.all else [args.dataset]
    for ds in datasets:
        run_one(ds, args.ckpt, args.finetune, args.seed, args.eval_batch, args.device, args.bpe)


if __name__ == "__main__":
    main()
