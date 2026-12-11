"""Unit tests for zarc_code.baselines and zarc_code.metrics."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest


def _ensure_zarc_submodules() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        import zarc_code.baselines  # noqa: F401
        import zarc_code.metrics  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "zarc_code.certified_exclusion":
            raise
        pkg_root = repo_root / "zarc_code"
        pkg = types.ModuleType("zarc_code")
        pkg.__path__ = [str(pkg_root)]
        sys.modules["zarc_code"] = pkg
        for mod_name in ("baselines", "metrics"):
            spec = importlib.util.spec_from_file_location(
                f"zarc_code.{mod_name}", pkg_root / f"{mod_name}.py"
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"zarc_code.{mod_name}"] = mod
            spec.loader.exec_module(mod)


_ensure_zarc_submodules()

from zarc_code.baselines import (  # noqa: E402
    ExactFlatIndex,
    FaissFilteredHNSWIndex,
    HnswlibFilteredIndex,
)
from zarc_code.metrics import (  # noqa: E402
    borderline_gold_survival,
    gold_retrieval_metrics,
    multi_step_chain_stats,
    per_query_recall,
    rank_band_recall,
    recall_at_k,
)


def _brute_force_cosine(
    x: np.ndarray,
    q: np.ndarray,
    k: int,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    x64 = x.astype(np.float64)
    q64 = q.astype(np.float64)
    x_norm = x64 / np.where(
        np.linalg.norm(x64, axis=1, keepdims=True) > 0,
        np.linalg.norm(x64, axis=1, keepdims=True),
        1.0,
    )
    q_norm = q64 / np.where(
        np.linalg.norm(q64, axis=1, keepdims=True) > 0,
        np.linalg.norm(q64, axis=1, keepdims=True),
        1.0,
    )
    sims = q_norm @ x_norm.T
    out_s = np.full((q.shape[0], k), -np.inf, dtype=np.float64)
    out_i = np.full((q.shape[0], k), -1, dtype=np.int64)
    for i in range(q.shape[0]):
        row_mask = np.ones(x.shape[0], dtype=bool) if mask is None else mask[i]
        valid = np.flatnonzero(row_mask)
        if valid.size == 0:
            continue
        take = min(k, valid.size)
        order = np.argsort(-sims[i, valid], kind="stable")[:take]
        out_i[i, :take] = valid[order]
        out_s[i, :take] = sims[i, valid[order]]
    return out_s, out_i


class TestExactFlatIndex:
    def test_fp64_fp32_mlx_match_bruteforce(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.normal(size=(120, 16))
        q = rng.normal(size=(15, 16))
        gt_s, gt_i = _brute_force_cosine(x, q, k=10)

        idx64 = ExactFlatIndex(16, dtype="float64", backend="numpy")
        ids = idx64.add(x)
        assert ids.dtype == np.int64
        np.testing.assert_array_equal(ids, np.arange(120, dtype=np.int64))
        s64, i64 = idx64.search(q, k=10)
        np.testing.assert_array_equal(i64, gt_i)
        np.testing.assert_allclose(s64, gt_s, atol=1e-12)

        idx32 = ExactFlatIndex(16, dtype="float32", backend="numpy")
        idx32.add(x)
        s32, i32 = idx32.search(q, k=10)
        assert s32.dtype == np.float32
        np.testing.assert_allclose(s32, gt_s, atol=1e-5)
        assert recall_at_k(i32, gt_i) == pytest.approx(1.0)

        idx_mlx = ExactFlatIndex(16, dtype="float32", backend="mlx")
        idx_mlx.add(x)
        s_mlx, i_mlx = idx_mlx.search(q, k=10)
        assert s_mlx.dtype == np.float32
        np.testing.assert_allclose(s_mlx, gt_s, atol=1e-5)
        assert recall_at_k(i_mlx, gt_i) == pytest.approx(1.0)

    def test_sparse_labels_filter_and_live_churn(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(30, 8))
        labels = np.array([i % 10 for i in range(30)])
        q = rng.normal(size=(4, 8))

        for kwargs in (
            {"dtype": "float64", "backend": "numpy"},
            {"dtype": "float32", "backend": "mlx"},
        ):
            idx = ExactFlatIndex(8, **kwargs)
            idx.add(x, labels=labels)

            # Only 3 items have label==2, asking for k=5 -> 2 padded slots.
            s, inds = idx.search(q, k=5, labels=2)
            assert inds.shape == (4, 5)
            assert np.all(inds[:, :3] >= 0)
            assert np.all(inds[:, 3:] == -1)
            assert np.all(np.isneginf(s[:, 3:]))
            mask_l2 = np.broadcast_to(labels == 2, (4, 30))
            _, gt_i = _brute_force_cosine(x, q, k=5, mask=mask_l2)
            np.testing.assert_array_equal(inds, gt_i)

            # Empty match returns all -1 and -inf.
            s0, i0 = idx.search(q, k=4, labels=999)
            assert np.all(i0 == -1)
            assert np.all(np.isneginf(s0))

            # Remove two items from label==2 and add one back; test idempotent remove.
            idx.remove([2, 12])
            idx.remove([2])  # idempotent
            assert idx.live_count == 28
            new_id = idx.add(rng.normal(size=(1, 8)), labels=[2])
            assert new_id.tolist() == [30]
            s_after, i_after = idx.search(q, k=5, labels=2)
            for row in i_after:
                valid = set(row[row >= 0].tolist())
                assert valid == {22, 30}

            # Per-query labels + callable filter together.
            q_labels = [0, 1, 2, 3]
            s_pq, i_pq = idx.search(
                q, k=5, labels=q_labels, filter=lambda doc_id: doc_id >= 10
            )
            for qi, row in enumerate(i_pq):
                for doc_id in row[row >= 0]:
                    assert doc_id >= 10
                    assert idx._labels[int(doc_id)] == q_labels[qi]

    def test_zero_vector_safe(self) -> None:
        idx = ExactFlatIndex(4, dtype="float64")
        idx.add(np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))
        s, i = idx.search(np.array([[1.0, 0.0, 0.0, 0.0]]), k=2)
        assert not np.any(np.isnan(s))
        assert i[0].tolist() == [1, 0]


class TestFilteredHNSWBaselines:
    @pytest.mark.parametrize("selectivity_mod", [1, 10, 100, 1000])
    def test_hnswlib_and_faiss_filtering_selectivities(
        self, selectivity_mod: int
    ) -> None:
        rng = np.random.default_rng(42)
        n, d = 2000, 16
        x = rng.normal(size=(n, d)).astype(np.float32)
        q = rng.normal(size=(10, d)).astype(np.float32)
        labels = np.arange(n) % selectivity_mod
        target = 0 if selectivity_mod > 1 else None

        oracle = ExactFlatIndex(d, dtype="float64")
        oracle.add(x, labels=labels)
        _, gt_i = oracle.search(q, k=10, labels=target)

        hnsw = HnswlibFilteredIndex(
            d, M=16, ef_construction=100, ef_search=64, max_elements=1000
        )
        hnsw.add(x, labels=labels)  # triggers resize_index from 1000 -> 2000
        assert hnsw.index.get_max_elements() >= n
        hs, hi = hnsw.search(q, k=10, labels=target)

        f_idx = FaissFilteredHNSWIndex(d, M=16, ef_construction=100, ef_search=64)
        f_idx.add(x, labels=labels)
        fs, fi = f_idx.search(q, k=10, labels=target)

        assert hi.shape == (10, 10)
        assert fi.shape == (10, 10)
        for row_s, row_i in [(hs, hi), (fs, fi)]:
            assert np.all(np.isneginf(row_s[row_i == -1]))
            assert not np.any(np.isnan(row_s))
            for doc_id in row_i[row_i >= 0]:
                if target is not None:
                    assert labels[int(doc_id)] == target

        if selectivity_mod == 1:
            assert recall_at_k(hi, gt_i) > 0.9
            assert recall_at_k(fi, gt_i) > 0.9
        elif selectivity_mod == 1000:
            # Only 2 matching elements exist; both must pad cleanly with -1.
            assert np.all(hi[:, 2:] == -1)
            assert np.all(fi[:, 2:] == -1)
            assert hnsw.n_short_results == 10
            assert f_idx.n_short_results == 10

    def test_hnswlib_partial_fallback_empty_and_dead_end_tracking(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rng = np.random.default_rng(9)
        n, d = 1500, 16
        x = rng.normal(size=(n, d)).astype(np.float32)
        q = rng.normal(size=(10, d)).astype(np.float32)
        # Only 4 items have label==0 (< k=10): hnswlib raises RuntimeError on k=10,
        # fallback binary-searches and returns the 4 items padded with -1/-inf.
        labels = np.where(np.arange(n) < 4, 0, 1)

        hnsw = HnswlibFilteredIndex(
            d, M=16, ef_construction=100, ef_search=32, max_elements=n
        )
        hnsw.add(x, labels=labels)
        s, inds = hnsw.search(q, k=10, labels=0)
        assert inds.shape == (10, 10)
        assert hnsw.n_queries_total == 10
        assert hnsw.n_short_results == 10
        assert hnsw.n_dead_ends == 0
        assert np.all(inds[:, :4] >= 0)
        assert np.all(inds[:, 4:] == -1)
        assert np.all(np.isneginf(s[:, 4:]))

        # Completely empty filter should return all -1/-inf without crashing.
        s_empty, i_empty = hnsw.search(q[:3], k=5, filter=lambda _: False)
        assert np.all(i_empty == -1)
        assert np.all(np.isneginf(s_empty))

        # Verify n_dead_ends increments when knn_query fails despite m_matching >= k.
        hnsw.reset_stats()
        real_index = hnsw.index

        class _CappedIndexProxy:
            def knn_query(self, q_arr: np.ndarray, k: int, **kwargs: object) -> tuple:
                if k > 2:
                    raise RuntimeError(
                        "Cannot return the results in a contiguous 2D array. Probably ef or M is too small"
                    )
                return real_index.knn_query(q_arr, k=k, **kwargs)

            def __getattr__(self, name: str) -> object:
                return getattr(real_index, name)

        monkeypatch.setattr(hnsw, "index", _CappedIndexProxy())
        s_de, i_de = hnsw.search(q[:2], k=10, labels=1)
        assert hnsw.n_queries_total == 2
        assert hnsw.n_short_results == 2
        assert hnsw.n_dead_ends == 2
        assert np.all(i_de[:, :2] >= 0)
        assert np.all(i_de[:, 2:] == -1)
        assert np.all(np.isneginf(s_de[:, 2:]))

    def test_faiss_clustered_dead_end_tracking(self) -> None:
        rng = np.random.default_rng(0)
        n, d = 2000, 32
        centers = rng.normal(size=(100, d)).astype(np.float32)
        x = np.repeat(centers, 20, axis=0) + 0.05 * rng.normal(size=(n, d)).astype(
            np.float32
        )
        labels = np.repeat(np.arange(100), 20)
        q = centers[:20] + 0.05 * rng.normal(size=(20, d)).astype(np.float32)

        f_idx = FaissFilteredHNSWIndex(d, M=16, ef_construction=200, ef_search=64)
        f_idx.add(x, labels=labels)
        s, inds = f_idx.search(q, k=10, labels=50)
        assert inds.shape == (20, 10)
        assert f_idx.n_queries_total == 20
        assert f_idx.n_short_results > 0
        assert f_idx.n_dead_ends > 0
        assert np.all(np.isneginf(s[inds == -1]))

    @pytest.mark.parametrize("allow_replace", [False, True])
    def test_hnswlib_and_faiss_live_add_remove(self, allow_replace: bool) -> None:
        rng = np.random.default_rng(11)
        d = 8
        x1 = rng.normal(size=(40, d)).astype(np.float32)
        x2 = rng.normal(size=(20, d)).astype(np.float32)
        q = rng.normal(size=(5, d)).astype(np.float32)
        remove_ids = list(range(0, 20))

        hnsw = HnswlibFilteredIndex(
            d,
            M=16,
            ef_construction=100,
            ef_search=32,
            max_elements=45,
            allow_replace_deleted=allow_replace,
        )
        ids1 = hnsw.add(x1, labels=np.zeros(40, dtype=int))
        hnsw.remove(remove_ids)
        ids2 = hnsw.add(x2, labels=np.ones(20, dtype=int))
        assert ids1.tolist() == list(range(40))
        assert ids2.tolist() == list(range(40, 60))
        assert hnsw.live_count == 40
        _, hi = hnsw.search(q, k=10)
        assert set(hi[hi >= 0].tolist()).isdisjoint(remove_ids)

        f_idx = FaissFilteredHNSWIndex(d, M=16, ef_construction=100, ef_search=32)
        f_idx.add(x1, labels=np.zeros(40, dtype=int))
        f_idx.remove(remove_ids)
        f_idx.add(x2, labels=np.ones(20, dtype=int))
        assert f_idx.live_count == 40
        _, fi = f_idx.search(q, k=10)
        assert set(fi[fi >= 0].tolist()).isdisjoint(remove_ids)

        # Per-query labels on Faiss HNSW
        _, fi_pq = f_idx.search(q, k=5, labels=[0, 1, 0, 1, 0])
        for qi, expected_lbl in enumerate([0, 1, 0, 1, 0]):
            for doc_id in fi_pq[qi][fi_pq[qi] >= 0]:
                assert f_idx._labels[int(doc_id)] == expected_lbl


class TestMetrics:
    def test_recall_and_padding(self) -> None:
        gt = np.array(
            [
                [10, 11, 12, 13],
                [20, 21, -1, -1],
                [-1, -1, -1, -1],
            ],
            dtype=np.int64,
        )
        pred = np.array(
            [
                [10, 99, 12, 98],
                [21, 20, -1, -1],
                [-1, -1, -1, -1],
            ],
            dtype=np.int64,
        )
        pqr = per_query_recall(pred, gt, k=4)
        np.testing.assert_allclose(pqr, [0.5, 1.0, 1.0])
        assert recall_at_k(pred, gt, k=4) == pytest.approx(2.5 / 3.0)

    def test_rank_band_recall(self) -> None:
        gt = np.array(
            [
                [0, 1, 2, 3, 4, 5],
                [10, 11, 12, 13, -1, -1],
            ],
            dtype=np.int64,
        )
        pred = np.array(
            [
                [0, 2, 5, -1],  # hits 1-2: {0}, 3-4: {2}, 5-6: {5}
                [10, 11, -1, -1],  # hits 1-2: {10, 11}, 3-4: {} (12, 13 missed)
            ],
            dtype=np.int64,
        )
        bands = rank_band_recall(pred, gt, bands=((1, 2), (3, 4), (5, 6)))
        assert bands["1-2"] == pytest.approx(3 / 4)
        assert bands["3-4"] == pytest.approx(1 / 4)
        assert bands["5-6"] == pytest.approx(1 / 2)

    def test_gold_retrieval_metrics(self) -> None:
        pred = np.array(
            [
                [5, 1, 5, 2, -1],  # duplicate 5 deduplicated; gold {2} at rank 3 (0-idx 2 after dedup)
                [9, 8, 7, 6, 5],  # gold {9, 7} at ranks 1 and 3
            ],
            dtype=np.int64,
        )
        gold = [{2}, {9, 7}]
        m = gold_retrieval_metrics(pred, gold, ks=(2, 10))
        assert m["Recall@2"] == pytest.approx((0.0 + 0.5) / 2.0)
        assert m["Recall@10"] == pytest.approx((1.0 + 1.0) / 2.0)
        assert m["MRR@10"] == pytest.approx((1.0 / 3.0 + 1.0) / 2.0)
        # Query 0: dcg = 1/log2(4), idcg = 1/log2(2) -> 0.5
        # Query 1: dcg = 1/log2(2) + 1/log2(4) = 1.5, idcg = 1/log2(2) + 1/log2(3)
        q0_ndcg = (1.0 / np.log2(4)) / (1.0 / np.log2(2))
        q1_ndcg = (1.0 / np.log2(2) + 1.0 / np.log2(4)) / (
            1.0 / np.log2(2) + 1.0 / np.log2(3)
        )
        assert m["NDCG@10"] == pytest.approx((q0_ndcg + q1_ndcg) / 2.0)

    def test_borderline_gold_survival(self) -> None:
        gt = np.array(
            [
                list(range(60)),  # q0: gold 5 -> rank 6 (1-10)
                list(range(60)),  # q1: gold 15 -> rank 16 (11-25)
                list(range(60)),  # q2: gold 30 -> rank 31 (26-50)
                list(range(60)),  # q3: gold 55 -> rank 56 (>50)
            ],
            dtype=np.int64,
        )
        pred = np.array(
            [
                [5, 1, 2, 3, 4],  # q0 survives
                [15, 0, 1, 2, 3],  # q1 survives
                [0, 1, 2, 3, 4],  # q2 missed
                [0, 1, 2, 3, 4],  # q3 missed
            ],
            dtype=np.int64,
        )
        stats = borderline_gold_survival(
            pred, gt, [{5}, {15}, {30}, {55}], pool_k=5, borderline_range=(11, 50)
        )
        assert stats["rank_counts"] == {"1-10": 1, "11-25": 1, "26-50": 1, ">50": 1}
        assert stats["n_borderline"] == 2
        assert stats["n_borderline_survived"] == 1
        assert stats["borderline_survival_rate"] == pytest.approx(0.5)
        assert stats["survival_by_band"]["11-25"] == pytest.approx(1.0)
        assert stats["survival_by_band"]["26-50"] == pytest.approx(0.0)

    def test_multi_step_chain_stats(self) -> None:
        # 4 healthy groups (100% hit rate), 1 broken group (0% hit rate), 5 queries each.
        hits = np.array([1] * 20 + [0] * 5, dtype=float)
        groups = [g for g in range(5) for _ in range(5)]
        stats = multi_step_chain_stats(
            hits, steps=5, group_ids=groups, n_samples=5000, seed=0
        )
        assert stats["single_step_hit_rate"] == pytest.approx(0.8)
        assert stats["independent_chain_survival"] == pytest.approx(0.8**5)
        assert stats["analytical_grouped_chain_survival"] == pytest.approx(0.8)
        assert stats["empirical_correlated_chain_survival"] == pytest.approx(
            0.8, abs=0.03
        )
