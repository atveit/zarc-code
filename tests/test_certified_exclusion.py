"""Comprehensive pytest suite for CertifiedExclusionIndex and CertexCodeIndex."""

from __future__ import annotations

import numpy as np
import pytest

from zarc_code.certex_backend import CertexCodeIndex
from zarc_code.certified_exclusion import (
    CertifiedExclusionIndex,
    _exact_scores_f64,
    verify_exact,
)


def _make_clustered_embeddings(
    n: int, dim: int, n_clusters: int = 32, noise: float = 0.08, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate clustered manifold embeddings (database and queries)."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    assign = rng.integers(0, n_clusters, size=n)
    xb = centers[assign] + noise * rng.standard_normal((n, dim)).astype(np.float32)
    return xb, centers


def _make_uniform_vectors(n: int, dim: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(n, dim)).astype(np.float32)


@pytest.mark.parametrize("metric", ["cosine", "l2", "ip"])
@pytest.mark.parametrize("backend", ["mlx", "numpy"])
@pytest.mark.parametrize("dist_kind", ["clustered", "uniform"])
def test_exact_fp64_parity_all_metrics_backends(
    metric: str, backend: str, dist_kind: str
) -> None:
    dim = 192
    n = 1600
    nq = 32
    k = 10
    rng = np.random.default_rng(123)

    if dist_kind == "clustered":
        xb, centers = _make_clustered_embeddings(n, dim, n_clusters=24, noise=0.07, seed=11)
        q_c = rng.integers(0, len(centers), size=nq)
        xq = centers[q_c] + 0.07 * rng.standard_normal((nq, dim)).astype(np.float32)
    else:
        xb = _make_uniform_vectors(n, dim, seed=13)
        xq = _make_uniform_vectors(nq, dim, seed=17)

    idx = CertifiedExclusionIndex(dim=dim, metric=metric, width="auto", backend=backend, seed=0)
    ids = idx.add(xb)
    assert np.array_equal(ids, np.arange(n, dtype=np.int64))

    scores, ret_idx, stats = idx.search_with_stats(xq, k=k)
    assert scores.shape == (nq, k)
    assert ret_idx.shape == (nq, k)
    assert stats.n_queries == nq

    recall = verify_exact(xb, xq, ret_idx, metric=metric, k=k)
    assert recall == 1.0

    # Check sorting order of returned scores
    if metric in {"cosine", "ip"}:
        assert np.all(scores[:, :-1] >= scores[:, 1:] - 1e-6)
    else:
        assert np.all(scores[:, :-1] <= scores[:, 1:] + 1e-6)


@pytest.mark.parametrize("selectivity", [0.10, 0.01, 0.001])
@pytest.mark.parametrize("partition_labels", [True, False])
def test_label_filtering_selectivity_and_sparse(
    selectivity: float, partition_labels: bool
) -> None:
    dim = 128
    n = 4000
    nq = 24
    k = 10
    rng = np.random.default_rng(99)

    xb, centers = _make_clustered_embeddings(n, dim, n_clusters=20, noise=0.1, seed=21)
    n_labels = max(1, int(round(1.0 / selectivity)))
    labels = rng.integers(0, n_labels, size=n, dtype=np.int64)
    # Force one label to be sparse (< k matches) to test -1 padding
    sparse_label = 999999
    sparse_ids = np.array([5, 17, 42], dtype=np.int64)
    labels[sparse_ids] = sparse_label

    xq = centers[rng.integers(0, len(centers), size=nq)] + 0.1 * rng.standard_normal(
        (nq, dim)
    ).astype(np.float32)
    q_labels = rng.choice(labels, size=nq)
    q_labels[0] = sparse_label  # 3 matches < k=10
    q_labels[1] = 888888  # 0 matches

    idx = CertifiedExclusionIndex(
        dim=dim,
        metric="cosine",
        width=64,
        backend="mlx",
        partition_labels=partition_labels,
        seed=0,
    )
    idx.add(xb, labels=labels)
    scores, ret_idx = idx.search(xq, k=k, query_labels=q_labels)

    recall = verify_exact(
        xb, xq, ret_idx, metric="cosine", labels=labels, query_labels=q_labels, k=k
    )
    assert recall == 1.0

    # Verify sparse query 0 has exactly 3 valid results and 7 (-1, -inf) slots
    assert set(ret_idx[0, :3].tolist()) == set(sparse_ids.tolist())
    assert np.all(ret_idx[0, 3:] == -1)
    assert np.all(scores[0, 3:] == -np.inf)

    # Verify zero-match query 1 has all (-1, -inf)
    assert np.all(ret_idx[1] == -1)
    assert np.all(scores[1] == -np.inf)


@pytest.mark.parametrize("backend", ["mlx", "numpy"])
def test_boolean_filter_masks_1d_and_2d(backend: str) -> None:
    dim = 96
    n = 1200
    nq = 15
    k = 8
    rng = np.random.default_rng(2026)

    xb, centers = _make_clustered_embeddings(n, dim, n_clusters=16, noise=0.09, seed=3)
    xq = centers[rng.integers(0, len(centers), size=nq)] + 0.09 * rng.standard_normal(
        (nq, dim)
    ).astype(np.float32)

    idx = CertifiedExclusionIndex(dim=dim, metric="l2", width=48, backend=backend, seed=0)
    idx.add(xb)

    # 1D bitset mask (~15% allowed)
    mask_1d = rng.random(n) < 0.15
    scores_1d, ret_1d = idx.search(xq, k=k, filter=mask_1d)
    for qi in range(nq):
        valid_ids = np.flatnonzero(mask_1d)
        gt_dists = _exact_scores_f64(xq[qi], xb[valid_ids], "l2")
        gt_top = valid_ids[np.argsort(gt_dists)[:k]]
        assert np.array_equal(ret_1d[qi], gt_top)
        assert np.all(np.isfinite(scores_1d[qi]))

    # 2D per-query bitset mask (including an empty row and a <k row)
    mask_2d = rng.random((nq, n)) < 0.2
    mask_2d[0, :] = False
    mask_2d[1, :] = False
    mask_2d[1, [10, 20, 30]] = True

    scores_2d, ret_2d = idx.search(xq, k=k, filter=mask_2d)
    assert np.all(ret_2d[0] == -1)
    assert np.all(scores_2d[0] == np.inf)
    assert set(ret_2d[1, :3].tolist()) == {10, 20, 30}
    assert np.all(ret_2d[1, 3:] == -1)
    assert np.all(scores_2d[1, 3:] == np.inf)

    for qi in range(2, nq):
        valid_ids = np.flatnonzero(mask_2d[qi])
        gt_dists = _exact_scores_f64(xq[qi], xb[valid_ids], "l2")
        gt_top = valid_ids[np.argsort(gt_dists)[:k]]
        assert np.array_equal(ret_2d[qi], gt_top)


@pytest.mark.parametrize("metric", ["cosine", "l2", "ip"])
def test_live_add_and_remove_three_rounds_including_top1_and_larger_norms(metric: str) -> None:
    dim = 128
    k = 10
    nq = 20
    rng = np.random.default_rng(777)

    # Round 1: initial add
    xb1 = rng.standard_normal((800, dim)).astype(np.float32)
    lbl1 = rng.integers(0, 5, size=800, dtype=np.int64)
    xq = rng.standard_normal((nq, dim)).astype(np.float32)

    idx = CertifiedExclusionIndex(
        dim=dim, metric=metric, width=64, backend="mlx", partition_labels=True, seed=0
    )
    ids1 = idx.add(xb1, labels=lbl1)
    assert np.array_equal(ids1, np.arange(800, dtype=np.int64))

    all_xb = xb1.copy()
    all_lbl = lbl1.copy()
    removed_mask = np.zeros(800, dtype=bool)

    _, ret1 = idx.search(xq, k=k)
    assert verify_exact(all_xb, xq, ret1, metric=metric, removed=removed_mask, k=k) == 1.0

    # Round 2: remove ALL current top-1 neighbors, plus add batch with 15x larger norms
    top1_r1 = np.unique(ret1[:, 0])
    idx.remove(top1_r1)
    removed_mask[top1_r1] = True

    xb2 = 15.0 * rng.standard_normal((300, dim)).astype(np.float32)
    lbl2 = rng.integers(0, 5, size=300, dtype=np.int64)
    ids2 = idx.add(xb2, labels=lbl2)
    assert np.array_equal(ids2, np.arange(800, 1100, dtype=np.int64))

    all_xb = np.concatenate([all_xb, xb2], axis=0)
    all_lbl = np.concatenate([all_lbl, lbl2], axis=0)
    removed_mask = np.concatenate([removed_mask, np.zeros(300, dtype=bool)])

    _, ret2 = idx.search(xq, k=k)
    assert verify_exact(all_xb, xq, ret2, metric=metric, removed=removed_mask, k=k) == 1.0
    assert not np.any(np.isin(ret2, top1_r1))

    # Round 3: remove top-1s from round 2 and test label-filtered query after >12.5% tail growth
    top1_r2 = np.unique(ret2[:, 0])
    idx.remove(top1_r2)
    removed_mask[top1_r2] = True

    xb3 = 40.0 * rng.standard_normal((400, dim)).astype(np.float32)
    lbl3 = rng.integers(0, 5, size=400, dtype=np.int64)
    ids3 = idx.add(xb3, labels=lbl3)
    assert np.array_equal(ids3, np.arange(1100, 1500, dtype=np.int64))

    all_xb = np.concatenate([all_xb, xb3], axis=0)
    all_lbl = np.concatenate([all_lbl, lbl3], axis=0)
    removed_mask = np.concatenate([removed_mask, np.zeros(400, dtype=bool)])

    q_labels = rng.integers(0, 5, size=nq, dtype=np.int64)
    _, ret3 = idx.search(xq, k=k, query_labels=q_labels)
    assert (
        verify_exact(
            all_xb,
            xq,
            ret3,
            metric=metric,
            labels=all_lbl,
            query_labels=q_labels,
            removed=removed_mask,
            k=k,
        )
        == 1.0
    )


@pytest.mark.parametrize("metric", ["cosine", "l2", "ip"])
@pytest.mark.parametrize("backend", ["mlx", "numpy"])
def test_certificate_soundness_and_pruning_on_clustered_embeddings(
    metric: str, backend: str
) -> None:
    dim = 256
    n = 3000
    nq = 30
    k = 10
    rng = np.random.default_rng(55)

    xb, centers = _make_clustered_embeddings(n, dim, n_clusters=30, noise=0.025, seed=55)
    xq = centers[rng.integers(0, len(centers), size=nq)] + 0.025 * rng.standard_normal(
        (nq, dim)
    ).astype(np.float32)
    # Mix in varied scales for L2/IP stress testing
    if metric in {"l2", "ip"}:
        scales = rng.uniform(0.5, 4.0, size=(n, 1)).astype(np.float32)
        xb = xb * scales

    idx = CertifiedExclusionIndex(
        dim=dim, metric=metric, width="auto", backend=backend, anchor_stride=16, seed=0
    )
    idx.add(xb)

    # 1. Soundness: lambda(q, x) <= exact_fp64_score(q, x) + 1e-9 for ALL pairs
    lambdas = idx.compute_lower_bounds(xq)
    assert lambdas.shape == (nq, n)
    for qi in range(nq):
        exact = _exact_scores_f64(xq[qi], xb, metric)
        assert np.all(lambdas[qi] <= exact + 1e-9)

    # 2. Pruning efficiency on clustered embeddings
    _, ret_idx, stats = idx.search_with_stats(xq, k=k)
    assert verify_exact(xb, xq, ret_idx, metric=metric, k=k) == 1.0
    assert stats.mean_verified < stats.mean_survivors < n
    assert 0.0 <= stats.verified_rate < stats.survivor_rate < 1.0
    assert stats.pruned_rate > 0.5


def test_zero_norm_cosine_and_tie_verification() -> None:
    dim = 64
    xb = np.zeros((20, dim), dtype=np.float32)
    # 12 identical unit vectors -> ties at boundary k=5
    xb[:12, 0] = 1.0
    # Remaining 8 are zero-norm vectors
    xq = np.zeros((2, dim), dtype=np.float32)
    xq[0, 0] = 1.0
    # xq[1] is all-zero vector

    idx = CertifiedExclusionIndex(dim=dim, metric="cosine", width=32, backend="mlx")
    idx.add(xb)
    scores, ret_idx = idx.search(xq, k=5)
    assert np.allclose(scores[0], 1.0, atol=1e-6)
    assert verify_exact(xb, xq, ret_idx, metric="cosine", k=5) == 1.0


def test_certex_backend_missing_raises_informative_importerror() -> None:
    try:
        import certex  # noqa: F401
        pytest.skip("certex CUDA package is installed in this environment")
    except ImportError:
        with pytest.raises(ImportError, match="cu129"):
            CertexCodeIndex(dim=128, metric="cosine")
