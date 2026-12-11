"""Rigorous retrieval evaluation metrics for filtered & borderline benchmarks."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

import numpy as np


def _validate_2d_indices(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.int64)
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2D (Q, k), got shape {out.shape}")
    return out


def per_query_recall(
    pred_I: np.ndarray,
    gt_I: np.ndarray,
    k: int | None = None,
) -> np.ndarray:
    """Compute per-query Recall@k against exact ground truth, ignoring `-1` padding.

    When a query has zero valid (`>= 0`) ground-truth entries, its recall is
    1.0 if `pred_I` also contains zero valid entries in the top-k slots, else 0.0.
    """
    pred = _validate_2d_indices(pred_I, "pred_I")
    gt = _validate_2d_indices(gt_I, "gt_I")
    if pred.shape[0] != gt.shape[0]:
        raise ValueError(
            f"Query count mismatch: pred_I has {pred.shape[0]}, gt_I has {gt.shape[0]}"
        )
    n_queries = pred.shape[0]
    if n_queries == 0:
        return np.empty(0, dtype=np.float64)

    eff_k = min(pred.shape[1], gt.shape[1]) if k is None else int(k)
    if eff_k < 0:
        raise ValueError(f"k must be non-negative, got {eff_k}")
    if eff_k == 0:
        return np.ones(n_queries, dtype=np.float64)

    pred_top = pred[:, :eff_k]
    gt_top = gt[:, :eff_k]
    recalls = np.zeros(n_queries, dtype=np.float64)
    for i in range(n_queries):
        gt_valid = {int(x) for x in gt_top[i] if x >= 0}
        pred_valid = {int(x) for x in pred_top[i] if x >= 0}
        if not gt_valid:
            recalls[i] = 1.0 if not pred_valid else 0.0
        else:
            recalls[i] = len(gt_valid & pred_valid) / len(gt_valid)
    return recalls


def recall_at_k(
    pred_I: np.ndarray,
    gt_I: np.ndarray,
    k: int | None = None,
) -> float:
    """Mean per-query Recall@k against exact FP64 ground truth."""
    recalls = per_query_recall(pred_I, gt_I, k=k)
    if recalls.size == 0:
        return 0.0
    return float(np.mean(recalls))


def rank_band_recall(
    pred_I: np.ndarray,
    gt_I: np.ndarray,
    bands: tuple[tuple[int, int], ...] = ((1, 10), (11, 25), (26, 50)),
) -> dict[str, float]:
    """Fraction of exact neighbors in each 1-indexed rank band `[lo, hi]` found in `pred_I`."""
    pred = _validate_2d_indices(pred_I, "pred_I")
    gt = _validate_2d_indices(gt_I, "gt_I")
    if pred.shape[0] != gt.shape[0]:
        raise ValueError(
            f"Query count mismatch: pred_I has {pred.shape[0]}, gt_I has {gt.shape[0]}"
        )
    n_queries = pred.shape[0]
    pred_sets = [{int(x) for x in pred[i] if x >= 0} for i in range(n_queries)]

    results: dict[str, float] = {}
    for lo, hi in bands:
        if lo < 1 or hi < lo:
            raise ValueError(f"Invalid 1-indexed rank band ({lo}, {hi})")
        band_key = f"{lo}-{hi}"
        if lo - 1 >= gt.shape[1]:
            results[band_key] = 0.0
            continue
        gt_band = gt[:, lo - 1 : hi]
        hits = 0
        total = 0
        for i in range(n_queries):
            valid_gt = [int(x) for x in gt_band[i] if x >= 0]
            total += len(valid_gt)
            p_set = pred_sets[i]
            for doc_id in valid_gt:
                if doc_id in p_set:
                    hits += 1
        results[band_key] = (hits / total) if total > 0 else 0.0
    return results


def _dedup_valid_row(row: np.ndarray, limit: int) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for raw in row[:limit]:
        doc_id = int(raw)
        if doc_id >= 0 and doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def gold_retrieval_metrics(
    pred_I: np.ndarray,
    gold_ids_per_query: Sequence[Collection[int]],
    ks: tuple[int, ...] = (10, 50),
) -> dict[str, float]:
    """Compute Recall@k, MRR@10, and NDCG@10 against dataset gold relevance IDs."""
    pred = _validate_2d_indices(pred_I, "pred_I")
    if pred.shape[0] != len(gold_ids_per_query):
        raise ValueError(
            f"Query count mismatch: pred_I has {pred.shape[0]}, "
            f"gold_ids_per_query has {len(gold_ids_per_query)}"
        )

    gold_sets = [{int(g) for g in g_list if int(g) >= 0} for g_list in gold_ids_per_query]
    valid_q = [i for i, g in enumerate(gold_sets) if g]

    metrics: dict[str, float] = {}
    for k in ks:
        if not valid_q:
            metrics[f"Recall@{k}"] = 0.0
            continue
        rec_sum = 0.0
        for i in valid_q:
            top_ids = set(_dedup_valid_row(pred[i], k))
            gold = gold_sets[i]
            rec_sum += len(top_ids & gold) / len(gold)
        metrics[f"Recall@{k}"] = rec_sum / len(valid_q)

    if not valid_q:
        metrics["MRR@10"] = 0.0
        metrics["NDCG@10"] = 0.0
        return metrics

    mrr_sum = 0.0
    ndcg_sum = 0.0
    for i in valid_q:
        gold = gold_sets[i]
        top10 = _dedup_valid_row(pred[i], 10)
        for rank_idx, doc_id in enumerate(top10, start=1):
            if doc_id in gold:
                mrr_sum += 1.0 / rank_idx
                break

        dcg = 0.0
        for j, doc_id in enumerate(top10):
            if doc_id in gold:
                dcg += 1.0 / np.log2(j + 2)
        ideal_n = min(10, len(gold))
        idcg = sum(1.0 / np.log2(j + 2) for j in range(ideal_n))
        ndcg_sum += dcg / idcg if idcg > 0.0 else 0.0

    metrics["MRR@10"] = mrr_sum / len(valid_q)
    metrics["NDCG@10"] = ndcg_sum / len(valid_q)
    return metrics


def borderline_gold_survival(
    pred_I: np.ndarray,
    gt_I: np.ndarray,
    gold_ids_per_query: Sequence[Collection[int]],
    pool_k: int = 50,
    borderline_range: tuple[int, int] = (11, 50),
) -> dict[str, Any]:
    """Measure exact-rank distribution of gold targets and Stage-1 survival in `pred_I[:, :pool_k]`."""
    pred = _validate_2d_indices(pred_I, "pred_I")
    gt = _validate_2d_indices(gt_I, "gt_I")
    n_queries = pred.shape[0]
    if gt.shape[0] != n_queries or len(gold_ids_per_query) != n_queries:
        raise ValueError("Mismatched query counts across pred_I, gt_I, and gold_ids_per_query")

    lo_b, hi_b = borderline_range
    if lo_b < 1 or hi_b < lo_b:
        raise ValueError(f"Invalid borderline_range {borderline_range}")

    buckets = ("1-10", "11-25", "26-50", ">50")
    rank_counts = {b: 0 for b in buckets}
    survived_counts = {b: 0 for b in buckets}
    n_valid_queries = 0
    n_borderline = 0
    n_borderline_survived = 0

    for i in range(n_queries):
        gold = {int(g) for g in gold_ids_per_query[i] if int(g) >= 0}
        if not gold:
            continue
        n_valid_queries += 1

        best_rank: int | None = None
        for r_idx, raw_id in enumerate(gt[i], start=1):
            doc_id = int(raw_id)
            if doc_id < 0:
                continue
            if doc_id in gold:
                best_rank = r_idx
                break

        if best_rank is not None and best_rank <= 10:
            bucket = "1-10"
        elif best_rank is not None and best_rank <= 25:
            bucket = "11-25"
        elif best_rank is not None and best_rank <= 50:
            bucket = "26-50"
        else:
            bucket = ">50"

        rank_counts[bucket] += 1
        pool_set = {int(x) for x in pred[i, :pool_k] if x >= 0}
        survived = bool(gold & pool_set)
        if survived:
            survived_counts[bucket] += 1

        if best_rank is not None and lo_b <= best_rank <= hi_b:
            n_borderline += 1
            if survived:
                n_borderline_survived += 1

    survival_by_band = {
        b: (survived_counts[b] / rank_counts[b]) if rank_counts[b] > 0 else 0.0
        for b in buckets
    }
    return {
        "n_queries": n_valid_queries,
        "rank_counts": rank_counts,
        "n_borderline": n_borderline,
        "n_borderline_survived": n_borderline_survived,
        "borderline_survival_rate": (
            (n_borderline_survived / n_borderline) if n_borderline > 0 else 0.0
        ),
        "survival_by_band": survival_by_band,
    }


def multi_step_chain_stats(
    per_query_exact_hits: np.ndarray | Sequence[bool | float],
    steps: int = 5,
    group_ids: Sequence[Any] | np.ndarray | None = None,
    n_samples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare single-step hit rate, independent `p**steps`, and correlated within-group chains."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    hits_raw = np.asarray(per_query_exact_hits, dtype=np.float64)
    if hits_raw.ndim != 1:
        raise ValueError(f"per_query_exact_hits must be 1D, got shape {hits_raw.shape}")
    n_queries = hits_raw.shape[0]
    if n_queries == 0:
        return {
            "single_step_hit_rate": 0.0,
            "independent_chain_survival": 0.0,
            "empirical_correlated_chain_survival": 0.0,
            "analytical_grouped_chain_survival": 0.0,
            "steps": int(steps),
            "n_queries": 0,
            "n_groups": 0,
        }

    hits = hits_raw >= 1.0 - 1e-12
    p = float(np.mean(hits))
    indep = float(p ** steps)

    if group_ids is None:
        groups = [0] * n_queries
    else:
        if len(group_ids) != n_queries:
            raise ValueError(
                f"group_ids length {len(group_ids)} != n_queries {n_queries}"
            )
        groups = [g.item() if isinstance(g, np.generic) else g for g in group_ids]

    group_to_indices: dict[Any, np.ndarray] = {}
    buckets: dict[Any, list[int]] = {}
    for idx, g in enumerate(groups):
        buckets.setdefault(g, []).append(idx)
    for g, idxs in buckets.items():
        group_to_indices[g] = np.asarray(idxs, dtype=np.int64)

    group_keys = list(group_to_indices.keys())
    group_weights = np.array(
        [group_to_indices[g].shape[0] for g in group_keys], dtype=np.float64
    )
    group_weights /= np.sum(group_weights)

    analytical_grouped = 0.0
    for g, w in zip(group_keys, group_weights):
        p_g = float(np.mean(hits[group_to_indices[g]]))
        analytical_grouped += float(w) * (p_g ** steps)

    rng = np.random.default_rng(seed)
    chosen_groups = rng.choice(len(group_keys), size=n_samples, p=group_weights)
    chain_hits = 0
    for g_idx in chosen_groups:
        pool = group_to_indices[group_keys[int(g_idx)]]
        replace = pool.shape[0] < steps
        picked = rng.choice(pool, size=steps, replace=replace)
        if bool(np.all(hits[picked])):
            chain_hits += 1

    return {
        "single_step_hit_rate": p,
        "independent_chain_survival": indep,
        "empirical_correlated_chain_survival": chain_hits / n_samples,
        "analytical_grouped_chain_survival": analytical_grouped,
        "steps": int(steps),
        "n_queries": int(n_queries),
        "n_groups": len(group_keys),
    }


__all__ = [
    "per_query_recall",
    "recall_at_k",
    "rank_band_recall",
    "gold_retrieval_metrics",
    "borderline_gold_survival",
    "multi_step_chain_stats",
]
