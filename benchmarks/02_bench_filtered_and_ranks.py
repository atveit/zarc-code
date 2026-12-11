#!/usr/bin/env python3
"""Benchmark 02: Filtered Retrieval Cliff & Borderline-Rank Survival Audit.

Part A — Filtered Retrieval Cliff on CodeSearchNet Python (45k functions):
    Evaluates Zarc (CertifiedExclusionIndex MLX), ExactFlat (MLX FP32),
    Faiss Filtered HNSW (efSearch=64 and efSearch=128), and hnswlib Filtered HNSW
    (efSearch=64) against an ExactFlat FP64 oracle across 5 filter regimes:
      1. unfiltered (100% selectivity)
      2. sel_10pct (10 repo-clustered buckets, ~10% selectivity)
      3. sel_1pct (100 repo-clustered buckets, ~1% selectivity)
      4. sel_0.1pct (1,000 repo-clustered buckets, ~0.1% selectivity)
      5. real_github_repo (actual 1,359 CodeSearchNet GitHub repos)

Part B — CoSQA Real Developer Search Borderline-Rank Audit (20.6k functions, 500 queries):
    Runs unfiltered and 1%-selectivity k-means repo-bucketed audits comparing
    Zarc MLX vs. Faiss HNSW (efSearch=64) vs. hnswlib (efSearch=64), measuring
    exact gold rank distributions (1-10, 11-25, 26-50, >50) and borderline survival.
"""

from __future__ import annotations

import argparse
import heapq
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np

# Ensure repo root is importable when invoked directly as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from zarc_code.baselines import (
    ExactFlatIndex,
    FaissFilteredHNSWIndex,
    HnswlibFilteredIndex,
)
from zarc_code.certified_exclusion import CertifiedExclusionIndex, verify_exact
from zarc_code.metrics import (
    borderline_gold_survival,
    gold_retrieval_metrics,
    multi_step_chain_stats,
    per_query_recall,
    rank_band_recall,
)


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    return _REPO_ROOT / p


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _l2_normalize_f32(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(xf, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.where(norms > 0.0, xf / safe, 0.0).astype(np.float32)


def _subsample_queries(n_total: int, max_queries: int, seed: int) -> np.ndarray:
    if max_queries <= 0 or max_queries >= n_total:
        return np.arange(n_total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_total, size=max_queries, replace=False)
    return np.sort(chosen).astype(np.int64)


def _group_repos_into_buckets(real_repo_ids: np.ndarray, n_buckets: int) -> np.ndarray:
    """Group entire real repositories into `n_buckets` balanced buckets.

    Preserves real repository-level semantic clustering in code embeddings while
    achieving tight selectivity (~1 / n_buckets) via greedy smallest-bucket
    assignment sorted by repository size descending.
    """
    repo_ids = np.asarray(real_repo_ids, dtype=np.int64)
    uniq_repos, inv, counts = np.unique(
        repo_ids, return_inverse=True, return_counts=True
    )
    n_repos = len(uniq_repos)
    if n_repos < n_buckets:
        raise ValueError(
            f"Cannot group {n_repos} unique repos into {n_buckets} non-empty repo buckets"
        )

    # Sort repos by size descending, then repo_id ascending for determinism.
    order = sorted(
        range(n_repos),
        key=lambda i: (-int(counts[i]), int(uniq_repos[i])),
    )
    heap: list[tuple[int, int]] = [(0, b) for b in range(n_buckets)]
    heapq.heapify(heap)

    repo_to_bucket = np.empty(n_repos, dtype=np.int64)
    for r_idx in order:
        cur_size, b_id = heapq.heappop(heap)
        repo_to_bucket[r_idx] = b_id
        heapq.heappush(heap, (cur_size + int(counts[r_idx]), b_id))

    return repo_to_bucket[inv]


def _kmeans_repo_buckets(
    corpus_emb: np.ndarray,
    n_clusters: int = 100,
    seed: int = 42,
) -> np.ndarray:
    """Cluster corpus embeddings into `n_clusters` spherical k-means repo buckets."""
    x_norm = np.ascontiguousarray(_l2_normalize_f32(corpus_emb), dtype=np.float32)
    dim = x_norm.shape[1]
    km = faiss.Kmeans(
        dim,
        n_clusters,
        niter=20,
        verbose=False,
        spherical=True,
        seed=seed,
    )
    km.train(x_norm)
    _, cluster_ids = km.index.search(x_norm, 1)
    return cluster_ids.ravel().astype(np.int64)


def _bucket_stats(doc_labels: np.ndarray | None, n_docs: int) -> dict[str, Any]:
    if doc_labels is None:
        return {
            "n_buckets": 1,
            "mean_bucket_size": float(n_docs),
            "min_bucket_size": int(n_docs),
            "max_bucket_size": int(n_docs),
            "mean_selectivity": 1.0,
        }
    _, counts = np.unique(doc_labels, return_counts=True)
    return {
        "n_buckets": int(len(counts)),
        "mean_bucket_size": float(np.mean(counts)),
        "min_bucket_size": int(np.min(counts)),
        "max_bucket_size": int(np.max(counts)),
        "mean_selectivity": float(np.mean(counts) / n_docs),
    }


def _set_baseline_labels(index: Any, doc_labels: np.ndarray | None) -> None:
    """Update item labels on a pre-built baseline index without rebuilding its HNSW graph."""
    n = index.total_count
    if doc_labels is None:
        index._labels[:] = [None] * n
    else:
        index._labels[:] = [int(v) for v in doc_labels]


def _search_index(
    index: Any,
    is_zarc: bool,
    queries: np.ndarray,
    k: int,
    q_labels: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, Any]:
    if is_zarc:
        scores, indices, stats = index.search_with_stats(
            queries, k=k, query_labels=q_labels
        )
        return scores, indices, stats
    scores, indices = index.search(queries, k=k, labels=q_labels)
    return scores, indices, None


def _evaluate_index_on_regime(
    index_name: str,
    index: Any,
    is_zarc: bool,
    corpus_emb: np.ndarray,
    query_emb: np.ndarray,
    gt_I_50: np.ndarray,
    gold_ids_per_query: list[list[int]],
    doc_labels: np.ndarray | None,
    q_labels: np.ndarray | None,
    expected_match_counts: np.ndarray,
    group_ids_for_5hop: np.ndarray | None,
    seed: int,
) -> dict[str, Any]:
    nq = query_emb.shape[0]
    n_warmup = min(8, nq)
    w_labels = None if q_labels is None else q_labels[:n_warmup]
    _ = _search_index(index, is_zarc, query_emb[:n_warmup], k=10, q_labels=w_labels)

    # Batch search at k=10
    if hasattr(index, "reset_stats"):
        index.reset_stats()
    t0 = time.perf_counter()
    _, pred_I_10, stats_10 = _search_index(
        index, is_zarc, query_emb, k=10, q_labels=q_labels
    )
    batch_10_s = time.perf_counter() - t0
    reported_dead_ends_10 = int(getattr(index, "n_dead_ends", 0))
    reported_short_10 = int(getattr(index, "n_short_results", 0))

    # Batch search at k=50
    if hasattr(index, "reset_stats"):
        index.reset_stats()
    t0 = time.perf_counter()
    _, pred_I_50, stats_50 = _search_index(
        index, is_zarc, query_emb, k=50, q_labels=q_labels
    )
    batch_50_s = time.perf_counter() - t0
    reported_dead_ends_50 = int(getattr(index, "n_dead_ends", 0))
    reported_short_50 = int(getattr(index, "n_short_results", 0))

    # Single-query latency distribution over 50 queries (batch=1, k=10)
    n_single = min(50, nq)
    single_indices = np.linspace(0, nq - 1, n_single, dtype=np.int64)
    single_lat_ms: list[float] = []
    for qi in single_indices.tolist():
        ql_single = None if q_labels is None else q_labels[qi : qi + 1]
        ts0 = time.perf_counter()
        _ = _search_index(
            index, is_zarc, query_emb[qi : qi + 1], k=10, q_labels=ql_single
        )
        single_lat_ms.append((time.perf_counter() - ts0) * 1000.0)

    # Recall and dead-end metrics
    per_q_r10 = per_query_recall(pred_I_10, gt_I_50, k=10)
    per_q_r50 = per_query_recall(pred_I_50, gt_I_50, k=50)
    r10 = float(np.mean(per_q_r10))
    r50 = float(np.mean(per_q_r50))
    exact_top10_rate = float(np.mean(per_q_r10 >= 1.0 - 1e-12))
    zero_recall_rate = float(np.mean(per_q_r10 <= 1e-12))
    zero_recall_rate_50 = float(np.mean(per_q_r50 <= 1e-12))

    valid_10 = np.sum(pred_I_10 >= 0, axis=1)
    valid_50 = np.sum(pred_I_50 >= 0, axis=1)
    exp_10 = np.minimum(10, expected_match_counts)
    exp_50 = np.minimum(50, expected_match_counts)
    n_dead_ends_10 = int(np.sum(valid_10 < exp_10))
    n_dead_ends_50 = int(np.sum(valid_50 < exp_50))

    # Rank band recall inside pred_I[:, :50]
    bands = rank_band_recall(
        pred_I_50[:, :50], gt_I_50, bands=((1, 10), (11, 25), (26, 50))
    )

    # Gold retrieval metrics + borderline gold survival
    gold_10 = gold_retrieval_metrics(pred_I_10, gold_ids_per_query, ks=(10,))
    gold_50 = gold_retrieval_metrics(pred_I_50, gold_ids_per_query, ks=(50,))
    gold_metrics = {
        "Recall@10": gold_10["Recall@10"],
        "Recall@50": gold_50["Recall@50"],
        "MRR@10": gold_10["MRR@10"],
        "NDCG@10": gold_10["NDCG@10"],
    }
    borderline = borderline_gold_survival(
        pred_I_50,
        gt_I_50,
        gold_ids_per_query,
        pool_k=50,
        borderline_range=(11, 50),
    )

    # Multi-step 5-hop survival
    multi_5hop = multi_step_chain_stats(
        per_q_r10,
        steps=5,
        group_ids=group_ids_for_5hop,
        n_samples=10_000,
        seed=seed,
    )

    result: dict[str, Any] = {
        "index": index_name,
        "recall_at_10": r10,
        "recall_at_50": r50,
        "exact_top10_rate": exact_top10_rate,
        "zero_recall_rate": zero_recall_rate,
        "zero_recall_rate_50": zero_recall_rate_50,
        "n_dead_ends": n_dead_ends_10,
        "n_dead_ends_50": n_dead_ends_50,
        "reported_dead_ends_10": reported_dead_ends_10,
        "reported_dead_ends_50": reported_dead_ends_50,
        "reported_short_results_10": reported_short_10,
        "reported_short_results_50": reported_short_50,
        "rank_band_recall": bands,
        "gold_metrics": gold_metrics,
        "borderline_gold_survival": borderline,
        "multi_step_5hop": multi_5hop,
        "batch_qps": float(nq / batch_10_s) if batch_10_s > 0 else 0.0,
        "batch_10_ms": batch_10_s * 1000.0,
        "batch_50_qps": float(nq / batch_50_s) if batch_50_s > 0 else 0.0,
        "batch_50_ms": batch_50_s * 1000.0,
        "single_query_p50_ms": float(np.percentile(single_lat_ms, 50)),
        "single_query_p99_ms": float(np.percentile(single_lat_ms, 99)),
        "single_query_mean_ms": float(np.mean(single_lat_ms)),
        "n_single_queries_timed": int(n_single),
    }

    if is_zarc:
        result["tie_aware_exact_recall_10"] = verify_exact(
            corpus_emb,
            query_emb,
            pred_I_10,
            metric="cosine",
            labels=doc_labels,
            query_labels=q_labels,
            k=10,
        )
        result["tie_aware_exact_recall_50"] = verify_exact(
            corpus_emb,
            query_emb,
            pred_I_50,
            metric="cosine",
            labels=doc_labels,
            query_labels=q_labels,
            k=50,
        )
        if stats_10 is not None:
            result["zarc_stats_k10"] = {
                "mean_survivors": stats_10.mean_survivors,
                "mean_verified": stats_10.mean_verified,
                "survivor_rate": stats_10.survivor_rate,
                "verified_rate": stats_10.verified_rate,
                "pruned_rate": stats_10.pruned_rate,
                "screen_ms": stats_10.screen_ms,
                "verify_ms": stats_10.verify_ms,
                "total_ms": stats_10.total_ms,
                "backend": stats_10.backend,
            }
        if stats_50 is not None:
            result["zarc_stats_k50"] = {
                "mean_survivors": stats_50.mean_survivors,
                "mean_verified": stats_50.mean_verified,
                "survivor_rate": stats_50.survivor_rate,
                "verified_rate": stats_50.verified_rate,
                "pruned_rate": stats_50.pruned_rate,
                "screen_ms": stats_50.screen_ms,
                "verify_ms": stats_50.verify_ms,
                "total_ms": stats_50.total_ms,
                "backend": stats_50.backend,
            }

    return result


def run_part_a_csn(
    csn_path: Path,
    max_queries: int,
    seed: int,
) -> dict[str, Any]:
    print(f"[Part A] Loading {csn_path} ...")
    data = np.load(csn_path, allow_pickle=False)
    corpus_emb = np.ascontiguousarray(data["corpus_emb"], dtype=np.float32)
    real_repo_ids = np.asarray(data["real_repo_ids"], dtype=np.int64)
    all_query_emb = np.ascontiguousarray(data["query_emb"], dtype=np.float32)
    all_gold_idx = np.asarray(data["query_gold_idx"], dtype=np.int64)
    all_q_repo_id = np.asarray(data["query_real_repo_id"], dtype=np.int64)
    repo_names = data["repo_names"] if "repo_names" in data else None

    q_sub = _subsample_queries(len(all_query_emb), max_queries, seed)
    query_emb = all_query_emb[q_sub]
    query_gold_idx = all_gold_idx[q_sub]
    query_real_repo_id = all_q_repo_id[q_sub]

    n_docs, dim = corpus_emb.shape
    nq = query_emb.shape[0]
    gold_ids_per_query = [[int(g)] for g in query_gold_idx]

    # Verify gold consistency with real_repo_ids
    gold_repo_match = bool(
        np.all(real_repo_ids[query_gold_idx] == query_real_repo_id)
    )
    if not gold_repo_match:
        query_real_repo_id = real_repo_ids[query_gold_idx]

    # Define 5 filter regimes (grouped at repository granularity)
    labels_10 = _group_repos_into_buckets(real_repo_ids, 10)
    labels_100 = _group_repos_into_buckets(real_repo_ids, 100)
    labels_1000 = _group_repos_into_buckets(real_repo_ids, 1000)

    regimes: list[tuple[str, np.ndarray | None]] = [
        ("unfiltered", None),
        ("sel_10pct", labels_10),
        ("sel_1pct", labels_100),
        ("sel_0.1pct", labels_1000),
        ("real_github_repo", real_repo_ids),
    ]

    # Pre-build oracle & static-graph baseline indices once so HNSW graphs are identical across regimes.
    print(f"[Part A] Building oracle + baseline indices (N={n_docs}, D={dim}, nq={nq})...")
    build_times_s: dict[str, float] = {}

    t0 = time.perf_counter()
    oracle = ExactFlatIndex(dim, dtype="float64", backend="numpy")
    oracle.add(corpus_emb)
    build_times_s["exact_flat_fp64"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    exact_mlx = ExactFlatIndex(dim, dtype="float32", backend="mlx")
    exact_mlx.add(corpus_emb)
    build_times_s["exact_flat_mlx"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    faiss_ef64 = FaissFilteredHNSWIndex(
        dim, M=16, ef_construction=200, ef_search=64
    )
    faiss_ef64.add(corpus_emb)
    build_times_s["faiss_hnsw_ef64"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    faiss_ef128 = FaissFilteredHNSWIndex(
        dim, M=16, ef_construction=200, ef_search=128
    )
    faiss_ef128.add(corpus_emb)
    build_times_s["faiss_hnsw_ef128"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    hnsw_ef64 = HnswlibFilteredIndex(
        dim, M=16, ef_construction=200, ef_search=64, max_elements=max(n_docs, 100_000)
    )
    hnsw_ef64.add(corpus_emb)
    build_times_s["hnswlib_ef64"] = time.perf_counter() - t0

    regime_results: dict[str, Any] = {}

    for regime_name, doc_labels in regimes:
        if doc_labels is None:
            q_labels = None
            expected_match_counts = np.full(nq, n_docs, dtype=np.int64)
        else:
            q_labels = doc_labels[query_gold_idx].astype(np.int64)
            assert np.all(doc_labels[query_gold_idx] == q_labels)
            uniq_lbls, counts = np.unique(doc_labels, return_counts=True)
            lbl_to_cnt = dict(zip(uniq_lbls.tolist(), counts.tolist()))
            expected_match_counts = np.array(
                [lbl_to_cnt[int(lbl)] for lbl in q_labels], dtype=np.int64
            )

        b_stats = _bucket_stats(doc_labels, n_docs)
        print(
            f"[Part A] Regime={regime_name} (buckets={b_stats['n_buckets']}, "
            f"mean_sel={b_stats['mean_selectivity']:.4f})"
        )

        # Build Zarc MLX index for this regime's label partitions
        t0 = time.perf_counter()
        zarc_mlx = CertifiedExclusionIndex(
            dim,
            metric="cosine",
            width=128,
            backend="mlx",
            partition_labels=True,
            seed=seed,
        )
        zarc_mlx.add(corpus_emb, labels=doc_labels)
        zarc_build_s = time.perf_counter() - t0

        # Update labels on oracle and baselines
        for b_idx in (oracle, exact_mlx, faiss_ef64, faiss_ef128, hnsw_ef64):
            _set_baseline_labels(b_idx, doc_labels)

        # Compute exact float64 ground truth top-50
        _, gt_I_50 = oracle.search(query_emb, k=50, labels=q_labels)

        indices_to_eval: list[tuple[str, Any, bool]] = [
            ("zarc_mlx", zarc_mlx, True),
            ("exact_flat_mlx", exact_mlx, False),
            ("faiss_hnsw_ef64", faiss_ef64, False),
            ("faiss_hnsw_ef128", faiss_ef128, False),
            ("hnswlib_ef64", hnsw_ef64, False),
        ]

        per_index: dict[str, Any] = {}
        for idx_name, idx_obj, is_zarc in indices_to_eval:
            res = _evaluate_index_on_regime(
                index_name=idx_name,
                index=idx_obj,
                is_zarc=is_zarc,
                corpus_emb=corpus_emb,
                query_emb=query_emb,
                gt_I_50=gt_I_50,
                gold_ids_per_query=gold_ids_per_query,
                doc_labels=doc_labels,
                q_labels=q_labels,
                expected_match_counts=expected_match_counts,
                group_ids_for_5hop=query_real_repo_id,
                seed=seed,
            )
            res["build_time_s"] = (
                zarc_build_s if is_zarc else build_times_s[idx_name]
            )
            per_index[idx_name] = res
            print(
                f"  - {idx_name:18s}: R@10={res['recall_at_10']:.4f} "
                f"R@50={res['recall_at_50']:.4f} "
                f"Exact10={res['exact_top10_rate']:.4f} "
                f"ZeroR={res['zero_recall_rate']:.4f} "
                f"DeadEnds10={res['n_dead_ends']} "
                f"BordSurv={res['borderline_gold_survival']['borderline_survival_rate']:.4f} "
                f"5hop={res['multi_step_5hop']['empirical_correlated_chain_survival']:.4f} "
                f"QPS={res['batch_qps']:.1f}"
            )

        regime_results[regime_name] = {
            "bucket_stats": b_stats,
            "indices": per_index,
        }

    return {
        "dataset": "csn_python_45k",
        "n_corpus": int(n_docs),
        "dim": int(dim),
        "n_queries": int(nq),
        "n_real_repos": int(len(repo_names)) if repo_names is not None else int(len(np.unique(real_repo_ids))),
        "gold_repo_match": gold_repo_match,
        "build_times_s": build_times_s,
        "regimes": regime_results,
    }


def run_part_b_cosqa(
    cosqa_path: Path,
    max_queries: int,
    seed: int,
) -> dict[str, Any]:
    print(f"[Part B] Loading {cosqa_path} ...")
    data = np.load(cosqa_path, allow_pickle=False)
    corpus_emb = np.ascontiguousarray(data["corpus_emb"], dtype=np.float32)
    all_query_emb = np.ascontiguousarray(data["query_emb"], dtype=np.float32)
    all_gold_idx = np.asarray(data["query_gold_idx"], dtype=np.int64)

    q_sub = _subsample_queries(len(all_query_emb), max_queries, seed)
    query_emb = all_query_emb[q_sub]
    query_gold_idx = all_gold_idx[q_sub]

    n_docs, dim = corpus_emb.shape
    nq = query_emb.shape[0]
    gold_ids_per_query = [[int(g)] for g in query_gold_idx]

    # Generate 100 semantic repo clusters via spherical k-means (~1% selectivity)
    print(f"[Part B] Clustering CoSQA ({n_docs} docs) into 100 spherical k-means buckets...")
    labels_100 = _kmeans_repo_buckets(corpus_emb, n_clusters=100, seed=seed)

    regimes: list[tuple[str, np.ndarray | None]] = [
        ("unfiltered", None),
        ("sel_1pct_kmeans100", labels_100),
    ]

    oracle = ExactFlatIndex(dim, dtype="float64", backend="numpy")
    oracle.add(corpus_emb)

    faiss_ef64 = FaissFilteredHNSWIndex(
        dim, M=16, ef_construction=200, ef_search=64
    )
    faiss_ef64.add(corpus_emb)

    hnsw_ef64 = HnswlibFilteredIndex(
        dim, M=16, ef_construction=200, ef_search=64, max_elements=max(n_docs, 100_000)
    )
    hnsw_ef64.add(corpus_emb)

    regime_results: dict[str, Any] = {}
    for regime_name, doc_labels in regimes:
        if doc_labels is None:
            q_labels = None
            expected_match_counts = np.full(nq, n_docs, dtype=np.int64)
            group_ids = None
        else:
            q_labels = doc_labels[query_gold_idx].astype(np.int64)
            assert np.all(doc_labels[query_gold_idx] == q_labels)
            uniq_lbls, counts = np.unique(doc_labels, return_counts=True)
            lbl_to_cnt = dict(zip(uniq_lbls.tolist(), counts.tolist()))
            expected_match_counts = np.array(
                [lbl_to_cnt[int(lbl)] for lbl in q_labels], dtype=np.int64
            )
            group_ids = q_labels

        b_stats = _bucket_stats(doc_labels, n_docs)
        print(
            f"[Part B] CoSQA Regime={regime_name} (buckets={b_stats['n_buckets']}, "
            f"mean_sel={b_stats['mean_selectivity']:.4f})"
        )

        zarc_mlx = CertifiedExclusionIndex(
            dim,
            metric="cosine",
            width=128,
            backend="mlx",
            partition_labels=True,
            seed=seed,
        )
        zarc_mlx.add(corpus_emb, labels=doc_labels)

        for b_idx in (oracle, faiss_ef64, hnsw_ef64):
            _set_baseline_labels(b_idx, doc_labels)

        _, gt_I_50 = oracle.search(query_emb, k=50, labels=q_labels)

        per_index: dict[str, Any] = {}
        for idx_name, idx_obj, is_zarc in (
            ("zarc_mlx", zarc_mlx, True),
            ("faiss_hnsw_ef64", faiss_ef64, False),
            ("hnswlib_ef64", hnsw_ef64, False),
        ):
            res = _evaluate_index_on_regime(
                index_name=idx_name,
                index=idx_obj,
                is_zarc=is_zarc,
                corpus_emb=corpus_emb,
                query_emb=query_emb,
                gt_I_50=gt_I_50,
                gold_ids_per_query=gold_ids_per_query,
                doc_labels=doc_labels,
                q_labels=q_labels,
                expected_match_counts=expected_match_counts,
                group_ids_for_5hop=group_ids,
                seed=seed,
            )
            per_index[idx_name] = res
            b_gold = res["borderline_gold_survival"]
            print(
                f"  - {idx_name:18s}: R@10={res['recall_at_10']:.4f} "
                f"R@50={res['recall_at_50']:.4f} "
                f"GoldR@10={res['gold_metrics']['Recall@10']:.4f} "
                f"GoldR@50={res['gold_metrics']['Recall@50']:.4f} "
                f"BordSurv={b_gold['borderline_survival_rate']:.4f} "
                f"({b_gold['n_borderline_survived']}/{b_gold['n_borderline']}) "
                f"Ranks={b_gold['rank_counts']}"
            )

        regime_results[regime_name] = {
            "bucket_stats": b_stats,
            "indices": per_index,
        }

    return {
        "dataset": "cosqa_20k",
        "n_corpus": int(n_docs),
        "dim": int(dim),
        "n_queries": int(nq),
        "regimes": regime_results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark 02: Filtered Retrieval Cliff & Borderline-Rank Audit"
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=500,
        help="Maximum queries to evaluate per dataset (default: 500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for query subsampling, k-means, and chain sampling (default: 42)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/filtered_and_ranks.json",
        help="Output JSON path (default: results/filtered_and_ranks.json)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    csn_path = _resolve_path("data_cache/csn_python_45k.npz")
    cosqa_path = _resolve_path("data_cache/cosqa_20k.npz")
    out_path = _resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    part_a = run_part_a_csn(csn_path, max_queries=args.max_queries, seed=args.seed)
    part_b = run_part_b_cosqa(cosqa_path, max_queries=args.max_queries, seed=args.seed)

    payload = {
        "metadata": {
            "script": "benchmarks/02_bench_filtered_and_ranks.py",
            "max_queries": int(args.max_queries),
            "seed": int(args.seed),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "elapsed_total_s": time.perf_counter() - t_start,
        },
        "part_a_filtered_retrieval_cliff": part_a,
        "part_b_cosqa_borderline_audit": part_b,
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, indent=2)

    print(f"[Done] Wrote results to {out_path} in {payload['metadata']['elapsed_total_s']:.2f}s")


if __name__ == "__main__":
    main()
