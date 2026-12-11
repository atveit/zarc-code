#!/usr/bin/env python3
"""Benchmark 04: Manifold Pruning Analysis & Apple Silicon MLX Unified-Memory Scaling.

Part A — Do Real Code Embeddings Prune? (Manifold vs. Uniform Random):
    Evaluates CertifiedExclusionIndex(..., width=m, backend="mlx") for
    projection widths m in [32, 64, 128, 192, 256] at k=10 and k=50 across:
      1. csn_python_45k (real CodeSearchNet Python embeddings, 45,283 x 384)
      2. cosqa_20k (real CoSQA Python embeddings, 20,604 x 384)
      3. uniform_random_45k (45,283 x 384 unit-normalized uniform-sphere vectors)
    Verifies 1.0000 recall against exact float64 ground truth on every configuration.

Part B — Apple Silicon Unified-Memory Screening Scaling (MLX GPU vs. NumPy CPU vs. ExactFlat):
    Measures screening latency (nq=128, width=128, 5-run median after warmup) across
    corpus sizes N in [10_000, 20_000, 45_283, 100_000, 200_000] (tiling
    csn_python_45k with 1e-3 Gaussian jitter above 45k to stay on the real code
    manifold), comparing MLX GPU vs. NumPy CPU vs. ExactFlat MLX/NumPy and
    recording FP16 screening-row vs. FP32 raw-vector memory footprints.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repo root is importable when invoked directly as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from zarc_code.baselines import ExactFlatIndex
from zarc_code.certified_exclusion import CertifiedExclusionIndex, verify_exact

WIDTHS = (32, 64, 128, 192, 256)
KS = (10, 50)
SCALING_SIZES = (10_000, 20_000, 45_283, 100_000, 200_000)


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


def _subsample_queries(
    query_emb: np.ndarray, max_queries: int, seed: int
) -> np.ndarray:
    n_total = query_emb.shape[0]
    if max_queries <= 0 or max_queries >= n_total:
        return np.ascontiguousarray(query_emb, dtype=np.float32)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n_total, size=max_queries, replace=False))
    return np.ascontiguousarray(query_emb[idx], dtype=np.float32)


def _benchmark_median_ms(
    fn: Callable[[], Any], n_warmup: int = 2, n_runs: int = 5
) -> tuple[float, list[float]]:
    for _ in range(n_warmup):
        fn()
    runs_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        runs_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(runs_ms)), runs_ms


def _make_manifold_corpus(
    base_corpus: np.ndarray, target_n: int, seed: int
) -> np.ndarray:
    """Create a corpus of size `target_n` on the real code manifold.

    Slices `base_corpus` when `target_n <= len(base_corpus)`, or tiles
    `base_corpus` and adds 1e-3 Gaussian jitter to tiled copies (re-normalized
    in float32) when `target_n > len(base_corpus)`.
    """
    n_base, dim = base_corpus.shape
    if target_n <= n_base:
        return np.ascontiguousarray(base_corpus[:target_n], dtype=np.float32)

    reps = (target_n + n_base - 1) // n_base
    tiled = np.tile(base_corpus, (reps, 1))[:target_n].astype(np.float32, copy=True)
    rng = np.random.default_rng(seed)
    jitter = rng.normal(0.0, 1e-3, size=(target_n - n_base, dim)).astype(np.float32)
    tiled[n_base:] = _l2_normalize_f32(tiled[n_base:] + jitter)
    return np.ascontiguousarray(tiled, dtype=np.float32)


def run_part_a_pruning(
    csn_corpus: np.ndarray,
    csn_queries: np.ndarray,
    cosqa_corpus: np.ndarray,
    cosqa_queries: np.ndarray,
    max_queries: int,
    seed: int,
) -> dict[str, Any]:
    nq_csn = min(max_queries, csn_queries.shape[0])
    nq_cosqa = min(max_queries, cosqa_queries.shape[0])
    q_csn = _subsample_queries(csn_queries, nq_csn, seed)
    q_cosqa = _subsample_queries(cosqa_queries, nq_cosqa, seed)

    n_rand, dim = csn_corpus.shape
    rng = np.random.default_rng(seed)
    rand_corpus = _l2_normalize_f32(
        rng.standard_normal((n_rand, dim)).astype(np.float32)
    )
    rand_queries = _l2_normalize_f32(
        rng.standard_normal((nq_csn, dim)).astype(np.float32)
    )

    datasets: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("csn_python_45k", csn_corpus, q_csn),
        ("cosqa_20k", cosqa_corpus, q_cosqa),
        ("uniform_random_45k", rand_corpus, rand_queries),
    ]

    results: dict[str, Any] = {}
    for ds_name, xb, xq in datasets:
        print(
            f"[Part A] Dataset={ds_name} (N={xb.shape[0]}, D={xb.shape[1]}, nq={xq.shape[0]})"
        )
        ds_entries: dict[str, Any] = {
            "n_corpus": int(xb.shape[0]),
            "dim": int(xb.shape[1]),
            "n_queries": int(xq.shape[0]),
            "by_k": {},
        }

        for k in KS:
            k_key = f"k_{k}"
            width_results: dict[str, Any] = {}
            for width in WIDTHS:
                idx = CertifiedExclusionIndex(
                    dim,
                    metric="cosine",
                    width=width,
                    backend="mlx",
                    partition_labels=True,
                    seed=seed,
                )
                t_build0 = time.perf_counter()
                idx.add(xb)
                idx._ensure_mx_rows()
                build_ms = (time.perf_counter() - t_build0) * 1000.0

                # Warmup MLX kernels before timed search_with_stats
                _ = idx.search(xq[: min(4, xq.shape[0])], k=k)

                _, pred_I, stats = idx.search_with_stats(xq, k=k)
                exact_recall = verify_exact(
                    xb, xq, pred_I, metric="cosine", k=k
                )
                if exact_recall < 1.0 - 1e-9:
                    raise AssertionError(
                        f"Exact FP64 recall verification failed on {ds_name} "
                        f"(k={k}, width={width}): got {exact_recall:.6f}"
                    )

                entry = {
                    "width": int(width),
                    "padded_width": int(idx.padded_width),
                    "k": int(k),
                    "backend": stats.backend,
                    "build_ms": float(build_ms),
                    "exact_fp64_recall": float(exact_recall),
                    "mean_survivors": float(stats.mean_survivors),
                    "survivor_rate": float(stats.survivor_rate),
                    "mean_verified": float(stats.mean_verified),
                    "verified_rate": float(stats.verified_rate),
                    "pruned_rate": float(stats.pruned_rate),
                    "screen_ms": float(stats.screen_ms),
                    "verify_ms": float(stats.verify_ms),
                    "total_ms": float(stats.total_ms),
                    "fp16_rows_mb": float(idx._rows_np.nbytes) / (1024.0 ** 2),
                }
                width_results[str(width)] = entry
                print(
                    f"  k={k:2d} m={width:3d} (P={idx.padded_width:3d}): "
                    f"exact_R={exact_recall:.4f} pruned={stats.pruned_rate * 100:6.2f}% "
                    f"surv={stats.mean_survivors:8.1f} ver={stats.mean_verified:8.1f} "
                    f"screen={stats.screen_ms:6.2f}ms verify={stats.verify_ms:7.2f}ms"
                )
            ds_entries["by_k"][k_key] = width_results
        results[ds_name] = ds_entries

    return results


def run_part_b_scaling(
    csn_corpus: np.ndarray,
    csn_queries: np.ndarray,
    seed: int,
    nq: int = 128,
    width: int = 128,
) -> dict[str, Any]:
    dim = csn_corpus.shape[1]
    if csn_queries.shape[0] >= nq:
        xq = np.ascontiguousarray(csn_queries[:nq], dtype=np.float32)
    else:
        reps = (nq + csn_queries.shape[0] - 1) // csn_queries.shape[0]
        xq = np.ascontiguousarray(
            np.tile(csn_queries, (reps, 1))[:nq], dtype=np.float32
        )
    q_norm = _l2_normalize_f32(xq)

    print(f"[Part B] Unified-Memory Screening Scaling (nq={nq}, width={width}, D={dim})")
    size_results: list[dict[str, Any]] = []

    for n_target in SCALING_SIZES:
        xb_n = _make_manifold_corpus(csn_corpus, n_target, seed=seed + n_target)

        # 1. Zarc MLX screening
        zarc_mlx = CertifiedExclusionIndex(
            dim, metric="cosine", width=width, backend="mlx", seed=seed
        )
        zarc_mlx.add(xb_n)
        zarc_mlx._ensure_mx_rows()

        def _run_zarc_mlx_screen() -> np.ndarray:
            q_rows, _, _, _, _ = zarc_mlx._encode_query_rows(xq)
            return zarc_mlx._screen_matmul(q_rows, zarc_mlx._rows_np, zarc_mlx._rows_mx)

        q_rows_pre, _, _, _, _ = zarc_mlx._encode_query_rows(xq)

        def _run_zarc_mlx_matmul_only() -> np.ndarray:
            return zarc_mlx._screen_matmul(
                q_rows_pre, zarc_mlx._rows_np, zarc_mlx._rows_mx
            )

        zarc_mlx_screen_ms, zarc_mlx_screen_runs = _benchmark_median_ms(
            _run_zarc_mlx_screen
        )
        zarc_mlx_matmul_ms, _ = _benchmark_median_ms(_run_zarc_mlx_matmul_only)
        zarc_mlx_full_k10_ms, _ = _benchmark_median_ms(
            lambda: zarc_mlx.search(xq, k=10)
        )

        # 2. Zarc NumPy CPU screening
        zarc_np = CertifiedExclusionIndex(
            dim, metric="cosine", width=width, backend="numpy", seed=seed
        )
        zarc_np.add(xb_n)

        def _run_zarc_np_screen() -> np.ndarray:
            q_rows, _, _, _, _ = zarc_np._encode_query_rows(xq)
            return zarc_np._screen_matmul(q_rows, zarc_np._rows_np, None)

        def _run_zarc_np_matmul_only() -> np.ndarray:
            return zarc_np._screen_matmul(q_rows_pre, zarc_np._rows_np, None)

        zarc_np_screen_ms, zarc_np_screen_runs = _benchmark_median_ms(
            _run_zarc_np_screen
        )
        zarc_np_matmul_ms, _ = _benchmark_median_ms(_run_zarc_np_matmul_only)
        zarc_np_full_k10_ms, _ = _benchmark_median_ms(
            lambda: zarc_np.search(xq, k=10)
        )

        # 3. ExactFlat MLX (FP32)
        ef_mlx = ExactFlatIndex(dim, dtype="float32", backend="mlx")
        ef_mlx.add(xb_n)
        exact_flat_mlx_ms, ef_mlx_runs = _benchmark_median_ms(
            lambda: ef_mlx.search(xq, k=10)
        )
        exact_flat_mlx_matmul_ms, _ = _benchmark_median_ms(
            lambda: ef_mlx._compute_scores_matrix(q_norm)
        )

        # 4. ExactFlat NumPy (FP32)
        ef_np = ExactFlatIndex(dim, dtype="float32", backend="numpy")
        ef_np.add(xb_n)
        exact_flat_np_ms, ef_np_runs = _benchmark_median_ms(
            lambda: ef_np.search(xq, k=10)
        )
        exact_flat_np_matmul_ms, _ = _benchmark_median_ms(
            lambda: ef_np._compute_scores_matrix(q_norm)
        )

        fp16_rows_mb = float(zarc_mlx._rows_np.nbytes) / (1024.0 ** 2)
        fp32_raw_mb = float(xb_n.nbytes) / (1024.0 ** 2)

        row = {
            "n_corpus": int(n_target),
            "nq": int(nq),
            "width": int(width),
            "padded_width": int(zarc_mlx.padded_width),
            "raw_dim": int(dim),
            "zarc_mlx_screen_ms": float(zarc_mlx_screen_ms),
            "zarc_mlx_matmul_only_ms": float(zarc_mlx_matmul_ms),
            "zarc_mlx_full_k10_ms": float(zarc_mlx_full_k10_ms),
            "zarc_numpy_screen_ms": float(zarc_np_screen_ms),
            "zarc_numpy_matmul_only_ms": float(zarc_np_matmul_ms),
            "zarc_numpy_full_k10_ms": float(zarc_np_full_k10_ms),
            "exact_flat_mlx_ms": float(exact_flat_mlx_ms),
            "exact_flat_mlx_matmul_ms": float(exact_flat_mlx_matmul_ms),
            "exact_flat_numpy_fp32_ms": float(exact_flat_np_ms),
            "exact_flat_numpy_matmul_ms": float(exact_flat_np_matmul_ms),
            "fp16_screening_rows_mb": fp16_rows_mb,
            "fp32_raw_vectors_mb": fp32_raw_mb,
            "memory_ratio_fp16_over_fp32": fp16_rows_mb / fp32_raw_mb,
            "mlx_vs_numpy_screen_speedup": (
                zarc_np_screen_ms / zarc_mlx_screen_ms if zarc_mlx_screen_ms > 0 else 0.0
            ),
            "exact_mlx_vs_zarc_mlx_screen_speedup": (
                exact_flat_mlx_ms / zarc_mlx_screen_ms if zarc_mlx_screen_ms > 0 else 0.0
            ),
            "runs_ms": {
                "zarc_mlx_screen": zarc_mlx_screen_runs,
                "zarc_numpy_screen": zarc_np_screen_runs,
                "exact_flat_mlx": ef_mlx_runs,
                "exact_flat_numpy_fp32": ef_np_runs,
            },
        }
        size_results.append(row)
        print(
            f"  N={n_target:7d}: zarc_mlx_screen={zarc_mlx_screen_ms:6.2f}ms "
            f"zarc_np_screen={zarc_np_screen_ms:6.2f}ms "
            f"exact_mlx={exact_flat_mlx_ms:6.2f}ms "
            f"exact_np={exact_flat_np_ms:6.2f}ms | "
            f"mem FP16={fp16_rows_mb:5.2f}MB vs FP32={fp32_raw_mb:6.2f}MB"
        )

    return {
        "nq": int(nq),
        "width": int(width),
        "n_warmup": 2,
        "n_runs": 5,
        "sizes": size_results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark 04: Manifold Pruning & Apple Silicon MLX Screening Scaling"
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=200,
        help="Maximum queries per dataset in Part A (default: 200)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/pruning_mlx.json",
        help="Output JSON path (default: results/pruning_mlx.json)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    csn_path = _resolve_path("data_cache/csn_python_45k.npz")
    cosqa_path = _resolve_path("data_cache/cosqa_20k.npz")
    out_path = _resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    csn_data = np.load(csn_path, allow_pickle=False)
    csn_corpus = np.ascontiguousarray(csn_data["corpus_emb"], dtype=np.float32)
    csn_queries = np.ascontiguousarray(csn_data["query_emb"], dtype=np.float32)

    cosqa_data = np.load(cosqa_path, allow_pickle=False)
    cosqa_corpus = np.ascontiguousarray(cosqa_data["corpus_emb"], dtype=np.float32)
    cosqa_queries = np.ascontiguousarray(cosqa_data["query_emb"], dtype=np.float32)

    part_a = run_part_a_pruning(
        csn_corpus=csn_corpus,
        csn_queries=csn_queries,
        cosqa_corpus=cosqa_corpus,
        cosqa_queries=cosqa_queries,
        max_queries=args.max_queries,
        seed=args.seed,
    )
    part_b = run_part_b_scaling(
        csn_corpus=csn_corpus,
        csn_queries=csn_queries,
        seed=args.seed,
        nq=128,
        width=128,
    )

    payload = {
        "metadata": {
            "script": "benchmarks/04_bench_pruning_mlx.py",
            "max_queries": int(args.max_queries),
            "seed": int(args.seed),
            "widths": list(WIDTHS),
            "ks": list(KS),
            "scaling_sizes": list(SCALING_SIZES),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "elapsed_total_s": time.perf_counter() - t_start,
        },
        "part_a_manifold_vs_uniform_pruning": part_a,
        "part_b_mlx_unified_memory_scaling": part_b,
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, indent=2)

    print(
        f"[Done] Wrote results to {out_path} in {payload['metadata']['elapsed_total_s']:.2f}s"
    )


if __name__ == "__main__":
    main()
