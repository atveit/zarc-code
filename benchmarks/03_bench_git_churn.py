"""Benchmark 03: Live git-commit AST churn & 50% monorepo churn stress test.

Part A: Real `git log` Tree-sitter AST commit replay on `data_cache/flask_repo`
        inside a multi-repo CodeSearchNet background index (`repo_id = 9999`).
Part B: 50% cumulative monorepo churn stress test (1,000 live commits deleting
        and inserting 10 real CodeSearchNet functions each on N=20,000 across
        100 real-repo buckets at 1% selectivity, plus unfiltered evaluation).
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zarc_code.ast_churn import CodeChunk, CommitDelta, extract_git_commit_churn
from zarc_code.baselines import (
    ExactFlatIndex,
    FaissFilteredHNSWIndex,
    HnswlibFilteredIndex,
)
from zarc_code.certified_exclusion import CertifiedExclusionIndex


FLASK_REPO_ID = 9999


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.where(norms > 0.0, arr / safe, 0.0).astype(np.float32)


def _pick_npz_array(npz: Any, candidates: tuple[str, ...]) -> np.ndarray | None:
    keys = set(npz.files)
    for name in candidates:
        if name in keys:
            return np.asarray(npz[name])
    return None


def _load_csn_corpus(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load CodeSearchNet embeddings, query embeddings, and integer repo labels."""
    if not npz_path.exists():
        raise FileNotFoundError(
            f"CodeSearchNet cache not found at {npz_path}. "
            "Run benchmarks/01_prepare_code_corpus.py first."
        )
    with np.load(npz_path, allow_pickle=True) as npz:
        doc_embs = _pick_npz_array(
            npz,
            (
                "corpus_emb",
                "doc_embeddings",
                "xb",
                "embeddings",
                "code_embeddings",
                "corpus_embeddings",
                "vectors",
                "X",
            ),
        )
        if doc_embs is None:
            raise KeyError(
                f"Could not find document embeddings in {npz_path}; keys={npz.files}"
            )
        doc_embs = _l2_normalize(doc_embs)

        query_embs = _pick_npz_array(
            npz,
            ("query_emb", "query_embeddings", "xq", "queries", "query_vectors", "Q"),
        )
        if query_embs is None:
            # Fallback if npz omitted query embeddings.
            rng_fb = np.random.default_rng(0)
            take = min(500, doc_embs.shape[0])
            noise = rng_fb.normal(scale=0.15, size=(take, doc_embs.shape[1])).astype(
                np.float32
            )
            query_embs = _l2_normalize(doc_embs[:take] + noise)
        else:
            query_embs = _l2_normalize(query_embs)

        raw_labels = _pick_npz_array(
            npz,
            (
                "real_repo_ids",
                "repo_ids",
                "repo_labels",
                "labels",
                "repos",
                "doc_repo_ids",
                "doc_repos",
                "group_ids",
            ),
        )
        if raw_labels is None:
            repo_labels = np.arange(doc_embs.shape[0], dtype=np.int64) % 100
        elif raw_labels.dtype.kind in {"i", "u"}:
            repo_labels = np.asarray(raw_labels, dtype=np.int64).ravel()
        else:
            str_vals = [str(v) for v in raw_labels.ravel().tolist()]
            uniq = {name: idx for idx, name in enumerate(sorted(set(str_vals)))}
            repo_labels = np.array([uniq[v] for v in str_vals], dtype=np.int64)

    return doc_embs, query_embs, repo_labels


def _bucketize_repo_labels(labels: np.ndarray, n_buckets: int = 100) -> np.ndarray:
    """Group whole repo IDs into `n_buckets` balanced buckets using greedy LPT."""
    counts: dict[int, int] = defaultdict(int)
    for lbl in labels.tolist():
        counts[int(lbl)] += 1

    sorted_repos = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    bucket_loads = [0] * n_buckets
    repo_to_bucket: dict[int, int] = {}

    for repo_id, cnt in sorted_repos:
        b = min(range(n_buckets), key=lambda idx: (bucket_loads[idx], idx))
        repo_to_bucket[repo_id] = b
        bucket_loads[b] += cnt

    return np.array([repo_to_bucket[int(lbl)] for lbl in labels], dtype=np.int64)


def _extract_docstring_or_signature(chunk: CodeChunk) -> str:
    """Build a concise semantic query string from a Python AST chunk."""
    doc = ""
    try:
        mod = ast.parse(chunk.text)
        for node in mod.body:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                extracted = ast.get_docstring(node, clean=True)
                if extracted:
                    doc = " ".join(extracted.strip().split())
                break
    except SyntaxError:
        pass

    if doc:
        first_sentence = doc.split("\n")[0][:240]
        return f"Flask {chunk.symbol_name} in {chunk.file_path}: {first_sentence}"

    lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
    sig = lines[0] if lines else chunk.symbol_name
    if sig.startswith("@") and len(lines) > 1:
        sig = f"{sig} {lines[1]}"
    return f"Flask {chunk.symbol_name} ({chunk.file_path}): {sig[:180]}"


def _build_flask_queries(
    base_chunks: list[CodeChunk],
    deltas: list[CommitDelta],
    n_queries: int,
    seed: int,
) -> list[str]:
    """Build deterministic semantic queries targeting Flask functions and commits."""
    candidates: list[str] = []
    seen: set[str] = set()

    for delta in deltas:
        msg = " ".join(delta.message.strip().split())
        if len(msg) >= 12:
            q = f"Flask change: {msg[:220]}"
            if q not in seen:
                seen.add(q)
                candidates.append(q)

    all_chunks = list(base_chunks)
    for delta in deltas:
        all_chunks.extend(delta.added_chunks)

    for chunk in all_chunks:
        q = _extract_docstring_or_signature(chunk)
        if q not in seen:
            seen.add(q)
            candidates.append(q)

    rng = np.random.default_rng(seed)
    if not candidates:
        return [f"Flask application helper {i}" for i in range(n_queries)]

    order = rng.permutation(len(candidates))
    ordered = [candidates[int(i)] for i in order]
    if len(ordered) >= n_queries:
        return ordered[:n_queries]

    out = list(ordered)
    while len(out) < n_queries:
        out.append(ordered[len(out) % len(ordered)])
    return out


def _embed_texts_bge(texts: list[str], batch_size: int = 128) -> np.ndarray:
    """Embed texts once with BAAI/bge-small-en-v1.5 on MPS (or CPU fallback)."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
    embs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.ascontiguousarray(embs, dtype=np.float32)


def _build_tie_aware_gt(
    gt_idx: ExactFlatIndex,
    queries: np.ndarray,
    query_labels: np.ndarray | None,
    k: int,
    tol: float = 1e-10,
) -> list[tuple[set[int], set[int], int]]:
    """Build tie-aware exact FP64 ground-truth sets (strictly-better, tied, expected)."""
    q64 = np.asarray(queries, dtype=np.float64)
    q_norms = np.linalg.norm(q64, axis=1, keepdims=True)
    safe_norms = np.where(q_norms > 0.0, q_norms, 1.0)
    q_norm = np.where(q_norms > 0.0, q64 / safe_norms, 0.0)
    all_scores = q_norm @ gt_idx._vectors.T
    live_mask = gt_idx._live[: gt_idx.total_count]
    labels_arr = np.asarray(gt_idx._labels, dtype=np.int64)

    specs: list[tuple[set[int], set[int], int]] = []
    for i in range(q64.shape[0]):
        mask_i = (
            live_mask
            if query_labels is None
            else (live_mask & (labels_arr == int(query_labels[i])))
        )
        valid_ids = np.flatnonzero(mask_i)
        expected = min(k, int(valid_ids.size))
        if expected == 0:
            specs.append((set(), set(), 0))
            continue
        scores_i = all_scores[i, valid_ids]
        kth_pos = len(scores_i) - expected
        thresh = float(np.partition(scores_i, kth_pos)[kth_pos])
        strict_ids = set(valid_ids[scores_i > thresh + tol].tolist())
        tied_ids = set(valid_ids[np.abs(scores_i - thresh) <= tol].tolist())
        specs.append((strict_ids, tied_ids, expected))
    return specs


def _tie_aware_per_query_recall(
    pred_I: np.ndarray,
    gt_specs: list[tuple[set[int], set[int], int]],
    k: int,
) -> np.ndarray:
    """Compute tie-aware per-query Recall@k matching verify_exact semantics."""
    recalls = np.zeros(len(gt_specs), dtype=np.float64)
    for i, (strict_ids, tied_ids, expected) in enumerate(gt_specs):
        row = pred_I[i, :k]
        if expected == 0:
            recalls[i] = 1.0 if np.all(row < 0) else 0.0
            continue
        tied_needed = expected - len(strict_ids)
        seen: set[int] = set()
        n_strict = 0
        n_tied = 0
        for raw_id in row[:expected]:
            vid = int(raw_id)
            if vid < 0 or vid in seen:
                continue
            seen.add(vid)
            if vid in strict_ids:
                n_strict += 1
            elif vid in tied_ids:
                n_tied += 1
        hits = n_strict + min(tied_needed, n_tied)
        recalls[i] = hits / float(expected)
    return recalls


def _evaluate_method(
    name: str,
    index: Any,
    queries: np.ndarray,
    gt_specs: list[tuple[set[int], set[int], int]],
    k: int,
    expected_k_per_query: np.ndarray,
    query_labels: np.ndarray | None,
) -> dict[str, Any]:
    """Run search and compute tie-aware Recall@k, exact top-k rate, dead ends, and latency."""
    if hasattr(index, "reset_stats"):
        index.reset_stats()

    t0 = time.perf_counter()
    if isinstance(index, CertifiedExclusionIndex):
        _, pred_I, stats = index.search_with_stats(
            queries, k=k, query_labels=query_labels
        )
    else:
        _, pred_I = index.search(queries, k=k, labels=query_labels)
        stats = None
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    per_q = _tie_aware_per_query_recall(pred_I, gt_specs, k=k)
    recall_k = float(np.mean(per_q)) if per_q.size > 0 else 0.0
    exact_rate = (
        float(np.mean(per_q >= 1.0 - 1e-12)) if per_q.size > 0 else 0.0
    )

    if hasattr(index, "n_dead_ends"):
        n_dead_ends = int(index.n_dead_ends)
    else:
        n_valid = np.sum(pred_I >= 0, axis=1)
        n_dead_ends = int(np.sum(n_valid < expected_k_per_query))

    nq = queries.shape[0]
    res: dict[str, Any] = {
        "recall_at_10": recall_k,
        "exact_top10_rate": exact_rate,
        "n_dead_ends": n_dead_ends,
        "query_ms": elapsed_ms,
        "query_ms_per_100q": elapsed_ms * (100.0 / max(1, nq)),
    }
    if stats is not None:
        res["pruned_rate"] = float(stats.pruned_rate)
        res["verified_rate"] = float(stats.verified_rate)
        res["screen_ms"] = float(stats.screen_ms)
        res["verify_ms"] = float(stats.verify_ms)
    return res


def _build_indices(
    dim: int,
    max_elements: int,
    seed: int,
) -> tuple[ExactFlatIndex, dict[str, Any]]:
    gt = ExactFlatIndex(dim, dtype="float64", backend="numpy")
    methods: dict[str, Any] = {
        "zarc_mlx": CertifiedExclusionIndex(
            dim, metric="cosine", width="auto", backend="mlx", seed=seed
        ),
        "faiss_hnsw_ef64": FaissFilteredHNSWIndex(
            dim, M=16, ef_construction=200, ef_search=64
        ),
        "hnswlib_tombstone": HnswlibFilteredIndex(
            dim,
            M=16,
            ef_construction=200,
            ef_search=64,
            max_elements=max_elements,
            allow_replace_deleted=False,
        ),
        "hnswlib_replace": HnswlibFilteredIndex(
            dim,
            M=16,
            ef_construction=200,
            ef_search=64,
            max_elements=max_elements,
            allow_replace_deleted=True,
        ),
    }
    return gt, methods


def _warmup_indices(
    methods: dict[str, Any],
    q_sample: np.ndarray,
    q_labels: np.ndarray | None,
    k: int = 10,
) -> None:
    for idx in methods.values():
        if isinstance(idx, CertifiedExclusionIndex):
            idx.search(q_sample, k=k, query_labels=q_labels)
        else:
            idx.search(q_sample, k=k, labels=q_labels)
        if hasattr(idx, "reset_stats"):
            idx.reset_stats()


def run_part_a_flask_git_churn(
    flask_repo_path: Path,
    csn_embs: np.ndarray,
    csn_labels: np.ndarray,
    seed: int,
    n_bg: int = 15_000,
    n_queries: int = 150,
    max_commits: int = 500,
) -> dict[str, Any]:
    """Part A: Real `git log` Tree-sitter AST commit replay on `pallets/flask`."""
    if not flask_repo_path.is_dir():
        raise FileNotFoundError(
            f"Flask repository not found at {flask_repo_path}. "
            "Run benchmarks/01_prepare_code_corpus.py first."
        )

    t0 = time.perf_counter()
    base_chunks, deltas = extract_git_commit_churn(
        flask_repo_path, max_commits=max_commits, min_changed_chunks=1
    )
    ast_extract_s = time.perf_counter() - t0
    if not base_chunks:
        raise RuntimeError(f"No Python AST chunks extracted from {flask_repo_path}")

    # Collect all unique AST chunk texts across base snapshot + every commit delta.
    text_to_idx: dict[str, int] = {}
    unique_texts: list[str] = []
    for chunk in base_chunks:
        if chunk.text not in text_to_idx:
            text_to_idx[chunk.text] = len(unique_texts)
            unique_texts.append(chunk.text)
    for delta in deltas:
        for chunk in delta.added_chunks:
            if chunk.text not in text_to_idx:
                text_to_idx[chunk.text] = len(unique_texts)
                unique_texts.append(chunk.text)

    query_texts = _build_flask_queries(
        base_chunks, deltas, n_queries=n_queries, seed=seed
    )

    t_emb = time.perf_counter()
    all_embs = _embed_texts_bge(unique_texts + query_texts)
    embed_s = time.perf_counter() - t_emb
    chunk_embs = all_embs[: len(unique_texts)]
    q_flask = all_embs[len(unique_texts) :]

    # Sample background CodeSearchNet functions and reserve repo_id=9999 for Flask.
    rng = np.random.default_rng(seed)
    n_bg_eff = min(n_bg, csn_embs.shape[0])
    bg_perm = rng.choice(csn_embs.shape[0], size=n_bg_eff, replace=False)
    bg_embs = csn_embs[bg_perm]
    bg_labels = csn_labels[bg_perm].copy()
    bg_labels = np.where(bg_labels == FLASK_REPO_ID, FLASK_REPO_ID - 1, bg_labels)

    flask_base_embs = np.stack(
        [chunk_embs[text_to_idx[c.text]] for c in base_chunks], axis=0
    )
    flask_base_labels = np.full(len(base_chunks), FLASK_REPO_ID, dtype=np.int64)

    init_embs = np.vstack([bg_embs, flask_base_embs])
    init_labels = np.concatenate([bg_labels, flask_base_labels])

    total_added = sum(len(d.added_chunks) for d in deltas)
    max_elements = init_embs.shape[0] + total_added + 1024
    dim = init_embs.shape[1]

    gt_idx, methods = _build_indices(dim, max_elements=max_elements, seed=seed)
    gt_ids = gt_idx.add(init_embs, labels=init_labels)
    for idx in methods.values():
        m_ids = idx.add(init_embs, labels=init_labels)
        if m_ids.shape != gt_ids.shape or not np.array_equal(m_ids, gt_ids):
            raise RuntimeError("Index ID alignment mismatch during Part A init")

    live_key_to_id: dict[str, int] = {
        chunk.key: int(gt_ids[n_bg_eff + i]) for i, chunk in enumerate(base_chunks)
    }

    q_labels = np.full(q_flask.shape[0], FLASK_REPO_ID, dtype=np.int64)
    _warmup_indices(methods, q_flask[: min(5, len(q_flask))], q_labels[: min(5, len(q_flask))])

    n_commits = len(deltas)
    checkpoint_fracs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    checkpoint_steps = [round(f * n_commits) for f in checkpoint_fracs]
    step_to_fracs: dict[int, list[float]] = defaultdict(list)
    for f, s in zip(checkpoint_fracs, checkpoint_steps):
        step_to_fracs[s].append(f)

    cum_update_ms = {name: 0.0 for name in methods}
    cum_removed = 0
    cum_added = 0
    checkpoints: list[dict[str, Any]] = []

    def _record_checkpoint(step: int, frac: float) -> None:
        gt_specs = _build_tie_aware_gt(gt_idx, q_flask, q_labels, k=10)
        n_live_flask = len(live_key_to_id)
        expected_k = np.full(
            q_flask.shape[0], min(10, n_live_flask), dtype=np.int64
        )
        method_metrics: dict[str, Any] = {}
        for name, idx in methods.items():
            res = _evaluate_method(
                name, idx, q_flask, gt_specs, k=10, expected_k_per_query=expected_k, query_labels=q_labels
            )
            res["cum_update_ms"] = cum_update_ms[name]
            method_metrics[name] = res

        checkpoints.append(
            {
                "commit_step": step,
                "commit_fraction": frac,
                "flask_live_chunks": n_live_flask,
                "total_live_vectors": gt_idx.live_count,
                "total_allocated_vectors": gt_idx.total_count,
                "flask_corpus_share": n_live_flask / max(1, gt_idx.live_count),
                "cum_removed_chunks": cum_removed,
                "cum_added_chunks": cum_added,
                "methods": method_metrics,
            }
        )

    for frac in step_to_fracs.get(0, []):
        _record_checkpoint(0, frac)

    for step, delta in enumerate(deltas, start=1):
        rem_ids = [
            live_key_to_id.pop(k) for k in delta.removed_keys if k in live_key_to_id
        ]
        add_chunks = delta.added_chunks
        if add_chunks:
            add_embs = np.stack(
                [chunk_embs[text_to_idx[c.text]] for c in add_chunks], axis=0
            )
            add_lbls = np.full(len(add_chunks), FLASK_REPO_ID, dtype=np.int64)
        else:
            add_embs = np.empty((0, dim), dtype=np.float32)
            add_lbls = np.empty(0, dtype=np.int64)

        if rem_ids:
            gt_idx.remove(rem_ids)
        gt_new_ids = (
            gt_idx.add(add_embs, labels=add_lbls)
            if len(add_chunks) > 0
            else np.empty(0, dtype=np.int64)
        )

        for name, idx in methods.items():
            t_u0 = time.perf_counter()
            if rem_ids:
                idx.remove(rem_ids)
            if len(add_chunks) > 0:
                idx.add(add_embs, labels=add_lbls)
            cum_update_ms[name] += (time.perf_counter() - t_u0) * 1000.0

        for chunk, nid in zip(add_chunks, gt_new_ids):
            live_key_to_id[chunk.key] = int(nid)

        cum_removed += len(rem_ids)
        cum_added += len(add_chunks)

        for frac in step_to_fracs.get(step, []):
            _record_checkpoint(step, frac)

    return {
        "repo": "pallets/flask",
        "flask_repo_id": FLASK_REPO_ID,
        "n_background_vectors": n_bg_eff,
        "n_base_chunks": len(base_chunks),
        "n_replayed_commits": n_commits,
        "n_unique_ast_versions": len(unique_texts),
        "n_queries": q_flask.shape[0],
        "ast_extract_s": ast_extract_s,
        "embed_s": embed_s,
        "checkpoints": checkpoints,
    }


def run_part_b_monorepo_churn(
    csn_embs: np.ndarray,
    csn_queries: np.ndarray,
    csn_labels: np.ndarray,
    seed: int,
    n_init: int = 20_000,
    n_commits: int = 1_000,
    churn_per_commit: int = 10,
    n_buckets: int = 100,
    n_queries: int = 200,
) -> dict[str, Any]:
    """Part B: 50% cumulative monorepo churn stress test across 1,000 live commits."""
    total_needed = n_init + n_commits * churn_per_commit
    if csn_embs.shape[0] < total_needed:
        raise ValueError(
            f"Need at least {total_needed} CSN vectors, found {csn_embs.shape[0]}"
        )

    rng = np.random.default_rng(seed)
    bucket_labels = _bucketize_repo_labels(csn_labels, n_buckets=n_buckets)

    perm = rng.permutation(csn_embs.shape[0])
    init_sel = perm[:n_init]
    pool_sel = perm[n_init : n_init + n_commits * churn_per_commit]

    init_x = csn_embs[init_sel]
    init_labels = bucket_labels[init_sel]

    q_perm = rng.permutation(csn_queries.shape[0])[: min(n_queries, csn_queries.shape[0])]
    q_x = csn_queries[q_perm]
    nq_eff = q_x.shape[0]
    q_labels = np.arange(nq_eff, dtype=np.int64) % n_buckets

    dim = init_x.shape[1]
    max_elements = n_init + n_commits * churn_per_commit + 1024
    gt_idx, methods = _build_indices(dim, max_elements=max_elements, seed=seed)

    gt_ids = gt_idx.add(init_x, labels=init_labels)
    for idx in methods.values():
        m_ids = idx.add(init_x, labels=init_labels)
        if m_ids.shape != gt_ids.shape or not np.array_equal(m_ids, gt_ids):
            raise RuntimeError("Index ID alignment mismatch during Part B init")

    _warmup_indices(methods, q_x[: min(5, nq_eff)], q_labels[: min(5, nq_eff)])
    _warmup_indices(methods, q_x[: min(5, nq_eff)], None)

    live_ids: list[int] = gt_ids.tolist()
    live_bucket_counts = np.bincount(init_labels, minlength=n_buckets)

    checkpoint_commits = {0, 200, 400, 600, 800, 1000}
    cum_update_ms = {name: 0.0 for name in methods}
    checkpoints: list[dict[str, Any]] = []

    def _record_checkpoint(commit_step: int) -> None:
        churn_pct = (commit_step * churn_per_commit) / float(n_init) * 100.0
        gt_filt_specs = _build_tie_aware_gt(gt_idx, q_x, q_labels, k=10)
        gt_unfilt_specs = _build_tie_aware_gt(gt_idx, q_x, None, k=10)

        expected_k_filt = np.minimum(10, live_bucket_counts[q_labels]).astype(np.int64)
        expected_k_unfilt = np.full(nq_eff, min(10, len(live_ids)), dtype=np.int64)

        filtered_res: dict[str, Any] = {}
        unfiltered_res: dict[str, Any] = {}
        for name, idx in methods.items():
            f_m = _evaluate_method(
                name,
                idx,
                q_x,
                gt_filt_specs,
                k=10,
                expected_k_per_query=expected_k_filt,
                query_labels=q_labels,
            )
            f_m["cum_update_ms"] = cum_update_ms[name]
            filtered_res[name] = f_m

            u_m = _evaluate_method(
                name,
                idx,
                q_x,
                gt_unfilt_specs,
                k=10,
                expected_k_per_query=expected_k_unfilt,
                query_labels=None,
            )
            u_m["cum_update_ms"] = cum_update_ms[name]
            unfiltered_res[name] = u_m

        checkpoints.append(
            {
                "commit_step": commit_step,
                "churn_pct": churn_pct,
                "n_live": len(live_ids),
                "n_allocated": gt_idx.total_count,
                "filtered": filtered_res,
                "unfiltered": unfiltered_res,
            }
        )

    _record_checkpoint(0)

    # Track label per internal ID so bucket counts stay exact at every checkpoint.
    id_to_bucket: list[int] = init_labels.tolist()

    for commit_step in range(1, n_commits + 1):
        # Swap-remove 10 live IDs uniformly at random without replacement.
        picked_positions = sorted(
            rng.choice(len(live_ids), size=churn_per_commit, replace=False).tolist(),
            reverse=True,
        )
        del_ids: list[int] = []
        for pos in picked_positions:
            last = live_ids.pop()
            if pos < len(live_ids):
                vid = live_ids[pos]
                live_ids[pos] = last
            else:
                vid = last
            del_ids.append(vid)
            live_bucket_counts[id_to_bucket[vid]] -= 1

        start = (commit_step - 1) * churn_per_commit
        add_sel = pool_sel[start : start + churn_per_commit]
        add_x = csn_embs[add_sel]
        add_lbls = bucket_labels[add_sel]

        gt_idx.remove(del_ids)
        new_ids = gt_idx.add(add_x, labels=add_lbls)
        for nid, b in zip(new_ids.tolist(), add_lbls.tolist()):
            live_ids.append(nid)
            id_to_bucket.append(b)
            live_bucket_counts[b] += 1

        for name, idx in methods.items():
            t_u0 = time.perf_counter()
            idx.remove(del_ids)
            idx.add(add_x, labels=add_lbls)
            cum_update_ms[name] += (time.perf_counter() - t_u0) * 1000.0

        if commit_step in checkpoint_commits:
            _record_checkpoint(commit_step)

    return {
        "n_initial": n_init,
        "n_commits": n_commits,
        "churn_per_commit": churn_per_commit,
        "n_buckets": n_buckets,
        "target_selectivity": 1.0 / n_buckets,
        "n_queries": nq_eff,
        "checkpoints": checkpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Zarc vs HNSW baselines under real git & monorepo churn."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--out",
        type=str,
        default="results/git_churn.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data_cache",
        help="Directory containing flask_repo and csn_python_45k.npz",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute() and not data_dir.exists():
        data_dir = REPO_ROOT / data_dir

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path if REPO_ROOT.exists() else out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    csn_embs, csn_queries, csn_labels = _load_csn_corpus(
        data_dir / "csn_python_45k.npz"
    )

    print("Running Part A: Real git-log Tree-sitter AST commit replay (pallets/flask)...")
    part_a = run_part_a_flask_git_churn(
        flask_repo_path=data_dir / "flask_repo",
        csn_embs=csn_embs,
        csn_labels=csn_labels,
        seed=args.seed,
    )

    print("Running Part B: 50% cumulative monorepo churn stress test (1,000 commits)...")
    part_b = run_part_b_monorepo_churn(
        csn_embs=csn_embs,
        csn_queries=csn_queries,
        csn_labels=csn_labels,
        seed=args.seed,
    )

    payload = {
        "seed": args.seed,
        "dim": int(csn_embs.shape[1]),
        "part_a_flask_git_churn": part_a,
        "part_b_monorepo_churn": part_b,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved git churn benchmark results to {out_path}")


if __name__ == "__main__":
    main()
