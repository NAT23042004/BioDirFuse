from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.stats import rankdata


def compute_ranks(scores: np.ndarray, labels: np.ndarray, filters: np.ndarray) -> List[float]:
    """
    Compute filtered ranks of true answers using the min-rank method,
    matching the reference implementation's ``cal_ranks`` exactly.

    Steps:
        1. Shift scores to be positive: ``scores - min + 1e-8``.
        2. Compute full (unfiltered) ranks using ``method="min"``.
        3. Zero out non-filter entities, then rank again → ``filter_rank``.
        4. Filtered rank = ``full_rank - filter_rank + 1``.

    Args:
        scores:  (batch_size, num_entities) raw model scores
        labels:  (batch_size, num_entities) one-hot matrix of current true answers
        filters: (batch_size, num_entities) one-hot matrix of ALL known answers
    Returns:
        List[float]: one filtered rank per true answer across the batch
    """
    # Shift scores to be strictly positive (reference does the same)
    scores = scores - np.min(scores, axis=1, keepdims=True) + 1e-8

    # Full rank over all entities (min-rank: ties get the lowest rank)
    full_rank = rankdata(-scores, method="min", axis=1)

    # Filter rank: zero out non-filter entities so they don't compete
    filter_scores = scores * filters
    filter_rank = rankdata(-filter_scores, method="min", axis=1)

    # Filtered rank for each true answer
    ranks = (full_rank - filter_rank + 1) * labels
    ranks = ranks[np.nonzero(ranks)]

    return list(ranks)


def compute_performance(ranks: np.ndarray, number_answers_per_query: List[int]) -> Dict[str, float]:
    """
    Compute filtered ranks of true answers.

    Args:
        ranks: (batch_size, num_entities)
        number_answers_per_query: (batch_size,)
    Returns:
        Dict[str, float]: Dictionary of metrics
    """
    mrr = float((1.0 / ranks).sum() / len(ranks))
    h1 = float(np.sum(ranks <= 1) / len(ranks))
    h3 = float(np.sum(ranks <= 3) / len(ranks))
    h10 = float(np.sum(ranks <= 10) / len(ranks))
    h50 = float(np.sum(ranks <= 50) / len(ranks))

    map_1 = _mean_average_precision(ranks, k=1, number_answers_per_query=number_answers_per_query)
    map_3 = _mean_average_precision(ranks, k=3, number_answers_per_query=number_answers_per_query)
    map_10 = _mean_average_precision(ranks, k=10, number_answers_per_query=number_answers_per_query)
    map_50 = _mean_average_precision(ranks, k=50, number_answers_per_query=number_answers_per_query)

    return {
        "mrr": mrr,
        "h1": h1,
        "h3": h3,
        "h10": h10,
        "h50": h50,
        "map_1": map_1,
        "map_3": map_3,
        "map_10": map_10,
        "map_50": map_50,
    }


def _mean_average_precision(ranks: np.ndarray, k: int, number_answers_per_query: List[int]) -> float:
    """
    Compute MAP@K over all queries.

    Args:
        ranks: (batch_size, num_entities)
        k: int
        number_answers_per_query: (batch_size,)
    Returns:
        float: MAP@K
    """
    if len(ranks) == 0:
        return 0.0

    start = 0
    average_precision_values: List[float] = []

    for num_answers in number_answers_per_query:
        end = start + num_answers
        # Extract the relevant ranks for this query
        average_precision_value = _average_precision(ranks[start:end], k)
        # Calculate AP for this query
        average_precision_values.append(average_precision_value)
        # Update the start index for the next query
        start += num_answers

    return float(np.mean(average_precision_values)) if average_precision_values else 0.0


def _average_precision(ranks: np.ndarray, k: int) -> float:
    """
    Compute AP@K for a single query.

    Sorts the ranks, removes duplicates, then accumulates precision at each
    hit position up to cutoff k.

    Args:
        ranks: (batch_size, num_entities)
        k: int
    Returns:
        float: AP@K
    """
    unique_ranks = np.sort(np.unique(ranks))
    total_relevant = len(unique_ranks)
    if total_relevant == 0:
        return 0.0

    average_precision_sum = 0.0
    number_of_hits = 0

    for i, rank in enumerate(unique_ranks):
        if rank <= k:
            number_of_hits += 1
            precision_at_i = number_of_hits / (i + 1)
            average_precision_sum += precision_at_i

    return average_precision_sum / total_relevant


def format_metrics(
    val_metrics: Dict[str, float] | None = None,
    test_metrics: Dict[str, float] | None = None,
    title: str = "Evaluation Results",
) -> tuple[str, str]:
    """
    Format metrics into a pretty table for the console and a compact log string.

    Args:
        val_metrics: Dictionary of validation metrics.
        test_metrics: Dictionary of test metrics.
        title: Title for the pretty table.
    Returns:
        tuple[str, str]: (pretty_table_string, compact_log_string)
    """
    header = f"║ {'Metric':<10} ║ {'Valid':>10} ║ {'Test':>10} ║"
    line = "╠════════════╬════════════╬════════════╣"
    bottom = "╚════════════╩════════════╩════════════╝"

    title_line = f"║ {title.center(34)} ║"
    title_top = "╔" + "═" * 36 + "╗"
    title_mid = "╠" + "═" * 12 + "╦" + "═" * 12 + "╦" + "═" * 12 + "╣"

    rows = []
    metric_names = ["MRR", "H@1", "H@3", "H@10", "H@50", "MAP@1", "MAP@3", "MAP@10", "MAP@50"]
    keys = ["mrr", "h1", "h3", "h10", "h50", "map_1", "map_3", "map_10", "map_50"]

    for name, key in zip(metric_names, keys, strict=True):
        v_val = val_metrics.get(key, 0.0) if val_metrics else 0.0
        t_val = test_metrics.get(key, 0.0) if test_metrics else 0.0
        rows.append(f"║ {name:<10} ║ {v_val:10.4f} ║ {t_val:10.4f} ║")

    pretty_table = "\n".join([title_top, title_line, title_mid, header, line] + rows + [bottom])

    # Also create a compact one-line string for logging
    log_str = ""
    for name, key in zip(metric_names, keys, strict=True):
        v_val = val_metrics.get(key, 0.0) if val_metrics else 0.0
        t_val = test_metrics.get(key, 0.0) if test_metrics else 0.0
        log_str += f"{name}(V|T): {v_val:.4f}|{t_val:.4f}  "

    return pretty_table, log_str
