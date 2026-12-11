"""Cosine retrieval baselines sharing a common add/remove/search interface.

All indices accept raw float vectors (cosine normalization is handled internally)
and expose:
    - add(x, labels=None) -> np.ndarray[int64]
    - remove(ids) -> None
    - search(q, k=10, labels=None, filter=None) -> (scores, indices)
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from typing import Any

import faiss
import hnswlib
import numpy as np


def _as_2d_array(x: np.ndarray, dim: int, dtype: np.dtype[Any]) -> np.ndarray:
    arr = np.asarray(x, dtype=dtype)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise ValueError(f"Expected shape (N, {dim}), got {arr.shape}")
    return arr


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return x / safe_norms


def _normalize_item_labels(labels: Any, n: int) -> list[Any]:
    if labels is None:
        return [None] * n
    if isinstance(labels, np.ndarray):
        if labels.ndim != 1 or labels.shape[0] != n:
            raise ValueError(f"Expected 1D labels of length {n}, got {labels.shape}")
        return [v.item() if isinstance(v, np.generic) else v for v in labels]
    label_list = list(labels)
    if len(label_list) != n:
        raise ValueError(f"Expected {n} labels, got {len(label_list)}")
    return label_list


def _resolve_query_label_specs(labels: Any, n_queries: int) -> tuple[bool, list[Any]]:
    """Resolve `search(..., labels=...)` into per-query target specs.

    Returns (is_uniform, specs) where each spec is:
      - None: no label constraint
      - set/frozenset: item label must be in the set
      - scalar: item label must equal scalar
    """
    if labels is None:
        return True, [None] * n_queries
    if isinstance(labels, (set, frozenset)):
        return True, [labels] * n_queries
    if isinstance(labels, (str, bytes, np.generic)) or not isinstance(
        labels, (Sequence, np.ndarray)
    ):
        val = labels.item() if isinstance(labels, np.generic) else labels
        return True, [val] * n_queries

    seq = [v.item() if isinstance(v, np.generic) else v for v in labels]
    if len(seq) == n_queries:
        first = seq[0] if seq else None
        is_uniform = all(s == first for s in seq)
        return is_uniform, seq

    # Sequence whose length differs from n_queries acts as a shared allowed-label set.
    allowed = set(seq)
    return True, [allowed] * n_queries


def _make_label_predicate(spec: Any) -> Callable[[Any], bool] | None:
    if spec is None:
        return None
    if isinstance(spec, (set, frozenset)):
        return lambda item_label, s=spec: item_label in s
    return lambda item_label, target=spec: item_label == target


def _make_id_predicate(flt: Any) -> Callable[[int], bool] | None:
    if flt is None:
        return None
    if callable(flt):
        return flt
    if isinstance(flt, np.ndarray) and flt.dtype == np.bool_:
        n = flt.shape[0]
        return lambda item_id, mask=flt, length=n: (
            0 <= item_id < length and bool(mask[item_id])
        )
    if isinstance(flt, (set, frozenset)):
        return lambda item_id, allowed=flt: item_id in allowed
    if isinstance(flt, Iterable):
        allowed = set(int(i) for i in flt)
        return lambda item_id, allowed=allowed: item_id in allowed
    raise TypeError(f"Unsupported filter type: {type(flt)!r}")


def _build_allowed_mask(
    live: np.ndarray,
    item_labels: list[Any],
    label_spec: Any,
    id_pred: Callable[[int], bool] | None,
) -> np.ndarray:
    n = len(item_labels)
    mask = live[:n].copy()
    label_pred = _make_label_predicate(label_spec)
    if label_pred is not None:
        label_mask = np.fromiter(
            (label_pred(lbl) for lbl in item_labels), dtype=bool, count=n
        )
        mask &= label_mask
    if id_pred is not None:
        active_ids = np.flatnonzero(mask)
        for idx in active_ids:
            if not id_pred(int(idx)):
                mask[idx] = False
    return mask


class _BaseRetrievalIndex:
    """Shared state and metadata helpers for all cosine retrieval baselines."""

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = int(dim)
        self._labels: list[Any] = []
        self._live = np.zeros(0, dtype=bool)
        self._live_count = 0
        self.n_queries_total = 0
        self.n_short_results = 0
        self.n_dead_ends = 0

    @property
    def total_count(self) -> int:
        return len(self._labels)

    @property
    def live_count(self) -> int:
        return self._live_count

    def reset_stats(self) -> None:
        self.n_queries_total = 0
        self.n_short_results = 0
        self.n_dead_ends = 0

    def _register_items(self, n: int, labels: Any) -> np.ndarray:
        start = len(self._labels)
        new_labels = _normalize_item_labels(labels, n)
        self._labels.extend(new_labels)
        new_live = np.ones(n, dtype=bool)
        self._live = np.concatenate([self._live, new_live]) if start > 0 else new_live
        self._live_count += n
        return np.arange(start, start + n, dtype=np.int64)

    def _validate_ids_and_mark_dead(self, ids: Sequence[int] | np.ndarray) -> list[int]:
        marked: list[int] = []
        n_total = len(self._labels)
        for raw_id in ids:
            idx = int(raw_id)
            if idx < 0 or idx >= n_total:
                raise IndexError(f"ID {idx} out of range [0, {n_total})")
            if self._live[idx]:
                self._live[idx] = False
                self._live_count -= 1
                marked.append(idx)
        return marked

    def _empty_results(
        self, n_queries: int, k: int, score_dtype: np.dtype[Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = np.full((n_queries, k), -np.inf, dtype=score_dtype)
        indices = np.full((n_queries, k), -1, dtype=np.int64)
        return scores, indices


class ExactFlatIndex(_BaseRetrievalIndex):
    """Exhaustive exact cosine similarity index (NumPy FP64/FP32 or MLX FP32)."""

    def __init__(
        self,
        dim: int,
        dtype: str = "float64",
        backend: str = "numpy",
    ) -> None:
        super().__init__(dim)
        if dtype not in ("float64", "float32"):
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float64' or 'float32'")
        if backend not in ("numpy", "mlx"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'numpy' or 'mlx'")
        if backend == "mlx" and dtype == "float64":
            raise ValueError("MLX GPU backend only supports dtype='float32'")

        self.dtype_str = dtype
        self.np_dtype = np.dtype(dtype)
        self.backend = backend
        self._vectors = np.empty((0, self.dim), dtype=self.np_dtype)
        self._mx = None
        self._mx_vectors = None
        if backend == "mlx":
            import mlx.core as mx

            self._mx = mx

    def add(
        self,
        x: np.ndarray,
        labels: Sequence[Any] | np.ndarray | None = None,
    ) -> np.ndarray:
        arr = _as_2d_array(x, self.dim, self.np_dtype)
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.int64)
        arr_norm = _l2_normalize(arr)
        ids = self._register_items(n, labels)
        if self._vectors.shape[0] == 0:
            self._vectors = arr_norm.copy()
        else:
            self._vectors = np.vstack([self._vectors, arr_norm])
        self._mx_vectors = None
        return ids

    def remove(self, ids: Sequence[int] | np.ndarray) -> None:
        self._validate_ids_and_mark_dead(ids)

    def _compute_scores_matrix(self, q_norm: np.ndarray) -> np.ndarray:
        if self.backend == "numpy":
            return q_norm @ self._vectors.T

        mx = self._mx
        assert mx is not None
        if self._mx_vectors is None:
            self._mx_vectors = mx.array(self._vectors, dtype=mx.float32)
        q_mx = mx.array(q_norm, dtype=mx.float32)
        scores_mx = q_mx @ self._mx_vectors.T
        mx.eval(scores_mx)
        return np.asarray(scores_mx, dtype=np.float32)

    def search(
        self,
        q: np.ndarray,
        k: int = 10,
        labels: Any = None,
        filter: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        q_arr = _as_2d_array(q, self.dim, self.np_dtype)
        n_queries = q_arr.shape[0]
        if n_queries == 0 or k == 0:
            return self._empty_results(n_queries, k, self.np_dtype)

        self.n_queries_total += n_queries
        if self._live_count == 0:
            self.n_short_results += n_queries
            return self._empty_results(n_queries, k, self.np_dtype)

        q_norm = _l2_normalize(q_arr)
        is_uniform, label_specs = _resolve_query_label_specs(labels, n_queries)
        id_pred = _make_id_predicate(filter)

        if self.backend == "mlx" and is_uniform:
            return self._search_mlx_uniform(
                q_norm, k, label_specs[0], id_pred
            )

        all_scores = self._compute_scores_matrix(q_norm)
        out_scores, out_indices = self._empty_results(n_queries, k, self.np_dtype)

        if is_uniform:
            shared_mask = _build_allowed_mask(
                self._live, self._labels, label_specs[0], id_pred
            )
            masks = [shared_mask] * n_queries
        else:
            masks = [
                _build_allowed_mask(self._live, self._labels, spec, id_pred)
                for spec in label_specs
            ]

        for i in range(n_queries):
            valid_ids = np.flatnonzero(masks[i])
            n_valid = valid_ids.shape[0]
            if n_valid == 0:
                self.n_short_results += 1
                continue
            take = min(k, n_valid)
            if take < k:
                self.n_short_results += 1
            cand_scores = all_scores[i, valid_ids]
            if take == n_valid:
                order = np.argsort(-cand_scores, kind="stable")
            else:
                part = np.argpartition(-cand_scores, take - 1)[:take]
                order = part[np.argsort(-cand_scores[part], kind="stable")]
            out_indices[i, :take] = valid_ids[order]
            out_scores[i, :take] = cand_scores[order]

        return out_scores, out_indices

    def _search_mlx_uniform(
        self,
        q_norm: np.ndarray,
        k: int,
        label_spec: Any,
        id_pred: Callable[[int], bool] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        mx = self._mx
        assert mx is not None
        n_queries = q_norm.shape[0]
        if self._mx_vectors is None:
            self._mx_vectors = mx.array(self._vectors, dtype=mx.float32)

        mask = _build_allowed_mask(self._live, self._labels, label_spec, id_pred)
        n_valid = int(np.count_nonzero(mask))
        if n_valid == 0:
            self.n_short_results += n_queries
            return self._empty_results(n_queries, k, self.np_dtype)

        q_mx = mx.array(q_norm, dtype=mx.float32)
        scores_mx = q_mx @ self._mx_vectors.T
        if n_valid < self.total_count:
            mask_mx = mx.array(mask)
            scores_mx = mx.where(mask_mx, scores_mx, -mx.inf)

        take = min(k, n_valid)
        if take < k:
            self.n_short_results += n_queries

        if take == self.total_count:
            top_idx_mx = mx.argsort(-scores_mx, axis=-1)[:, :take]
        else:
            part_idx_mx = mx.argpartition(-scores_mx, kth=take - 1, axis=-1)[:, :take]
            part_scores_mx = mx.take_along_axis(scores_mx, part_idx_mx, axis=-1)
            local_order_mx = mx.argsort(-part_scores_mx, axis=-1)
            top_idx_mx = mx.take_along_axis(part_idx_mx, local_order_mx, axis=-1)
        top_scores_mx = mx.take_along_axis(scores_mx, top_idx_mx, axis=-1)
        mx.eval(top_scores_mx, top_idx_mx)

        out_scores, out_indices = self._empty_results(n_queries, k, self.np_dtype)
        out_scores[:, :take] = np.asarray(top_scores_mx, dtype=np.float32)
        out_indices[:, :take] = np.asarray(top_idx_mx, dtype=np.int64)
        return out_scores, out_indices


class HnswlibFilteredIndex(_BaseRetrievalIndex):
    """hnswlib cosine HNSW index with true in-traversal Python `filter` support."""

    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        max_elements: int = 100_000,
        allow_replace_deleted: bool = False,
        num_threads: int = 1,
    ) -> None:
        super().__init__(dim)
        if max_elements <= 0:
            raise ValueError(f"max_elements must be positive, got {max_elements}")
        self.M = int(M)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.allow_replace_deleted = bool(allow_replace_deleted)
        self.num_threads = int(num_threads)

        self.index = hnswlib.Index(space="cosine", dim=self.dim)
        self.index.init_index(
            max_elements=int(max_elements),
            ef_construction=self.ef_construction,
            M=self.M,
            allow_replace_deleted=self.allow_replace_deleted,
        )
        self.index.set_ef(self.ef_search)

    def add(
        self,
        x: np.ndarray,
        labels: Sequence[Any] | np.ndarray | None = None,
    ) -> np.ndarray:
        arr = _as_2d_array(x, self.dim, np.dtype("float32"))
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.int64)

        ids = self._register_items(n, labels)
        needed = (
            self._live_count
            if self.allow_replace_deleted
            else self.total_count
        )
        cur_max = self.index.get_max_elements()
        if needed > cur_max:
            self.index.resize_index(max(cur_max * 2, needed))

        if self.allow_replace_deleted:
            self.index.add_items(
                arr, ids, num_threads=self.num_threads, replace_deleted=True
            )
        else:
            self.index.add_items(arr, ids, num_threads=self.num_threads)
        return ids

    def remove(self, ids: Sequence[int] | np.ndarray) -> None:
        marked = self._validate_ids_and_mark_dead(ids)
        for idx in marked:
            self.index.mark_deleted(idx)

    def _count_matching(
        self, label_spec: Any, id_pred: Callable[[int], bool] | None
    ) -> int:
        if label_spec is None and id_pred is None:
            return self._live_count
        mask = _build_allowed_mask(self._live, self._labels, label_spec, id_pred)
        return int(np.count_nonzero(mask))

    def _compose_filter(
        self, label_spec: Any, id_pred: Callable[[int], bool] | None
    ) -> Callable[[int], bool] | None:
        label_pred = _make_label_predicate(label_spec)
        if label_pred is None and id_pred is None:
            return None
        if label_pred is not None and id_pred is None:
            return lambda item_id, lp=label_pred, lbls=self._labels: lp(lbls[item_id])
        if label_pred is None and id_pred is not None:
            return id_pred
        assert label_pred is not None and id_pred is not None
        return lambda item_id, lp=label_pred, ip=id_pred, lbls=self._labels: (
            lp(lbls[item_id]) and ip(item_id)
        )

    def _single_query_with_fallback(
        self,
        q_row: np.ndarray,
        k_req: int,
        k_try: int,
        pred: Callable[[int], bool] | None,
        label_spec: Any,
        id_pred: Callable[[int], bool] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        out_s = np.full(k_req, -np.inf, dtype=np.float32)
        out_i = np.full(k_req, -1, dtype=np.int64)
        if k_try <= 0:
            self.n_short_results += 1
            return out_s, out_i

        kwargs: dict[str, Any] = {"num_threads": 1 if pred is not None else self.num_threads}
        if pred is not None:
            kwargs["filter"] = pred

        try:
            labs, dists = self.index.knn_query(q_row, k=k_try, **kwargs)
            got = labs.shape[1]
            out_i[:got] = labs[0].astype(np.int64, copy=False)
            out_s[:got] = (1.0 - dists[0]).astype(np.float32, copy=False)
            if got < k_req:
                self.n_short_results += 1
                m_match = self._count_matching(label_spec, id_pred)
                if got < min(k_req, m_match):
                    self.n_dead_ends += 1
            return out_s, out_i
        except RuntimeError:
            pass

        # Traversal dead-ended or fewer than k_try items matched: binary search largest r.
        best_labs: np.ndarray | None = None
        best_dists: np.ndarray | None = None
        lo, hi = 1, k_try - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            try:
                labs, dists = self.index.knn_query(q_row, k=mid, **kwargs)
                best_labs = labs[0]
                best_dists = dists[0]
                lo = mid + 1
            except RuntimeError:
                hi = mid - 1

        got = 0
        if best_labs is not None and best_dists is not None:
            got = best_labs.shape[0]
            out_i[:got] = best_labs.astype(np.int64, copy=False)
            out_s[:got] = (1.0 - best_dists).astype(np.float32, copy=False)

        self.n_short_results += 1
        m_match = self._count_matching(label_spec, id_pred)
        if got < min(k_req, m_match):
            self.n_dead_ends += 1
        return out_s, out_i

    def search(
        self,
        q: np.ndarray,
        k: int = 10,
        labels: Any = None,
        filter: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        q_arr = _as_2d_array(q, self.dim, np.dtype("float32"))
        n_queries = q_arr.shape[0]
        score_dtype = np.dtype("float32")
        if n_queries == 0 or k == 0:
            return self._empty_results(n_queries, k, score_dtype)

        self.n_queries_total += n_queries
        if self._live_count == 0:
            self.n_short_results += n_queries
            return self._empty_results(n_queries, k, score_dtype)

        self.index.set_ef(max(self.ef_search, k))
        is_uniform, label_specs = _resolve_query_label_specs(labels, n_queries)
        id_pred = _make_id_predicate(filter)
        k_try = min(k, self._live_count)

        # Fast batch path when filter/labels are uniform and all queries return k results.
        if is_uniform and k_try == k:
            pred = self._compose_filter(label_specs[0], id_pred)
            kwargs: dict[str, Any] = {
                "num_threads": 1 if pred is not None else self.num_threads
            }
            if pred is not None:
                kwargs["filter"] = pred
            try:
                labs, dists = self.index.knn_query(q_arr, k=k, **kwargs)
                return (1.0 - dists).astype(np.float32, copy=False), labs.astype(
                    np.int64, copy=False
                )
            except RuntimeError:
                pass

        out_scores, out_indices = self._empty_results(n_queries, k, score_dtype)
        cached_pred = (
            self._compose_filter(label_specs[0], id_pred) if is_uniform else None
        )
        for i in range(n_queries):
            spec = label_specs[i]
            pred = cached_pred if is_uniform else self._compose_filter(spec, id_pred)
            s_row, i_row = self._single_query_with_fallback(
                q_arr[i : i + 1], k, k_try, pred, spec, id_pred
            )
            out_scores[i] = s_row
            out_indices[i] = i_row

        return out_scores, out_indices


class FaissFilteredHNSWIndex(_BaseRetrievalIndex):
    """Faiss IndexHNSWFlat (METRIC_INNER_PRODUCT) with IDSelectorBitmap filtering."""

    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> None:
        super().__init__(dim)
        self.M = int(M)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.index = faiss.IndexHNSWFlat(
            self.dim, self.M, faiss.METRIC_INNER_PRODUCT
        )
        self.index.hnsw.efConstruction = self.ef_construction
        self.index.hnsw.efSearch = self.ef_search

    def add(
        self,
        x: np.ndarray,
        labels: Sequence[Any] | np.ndarray | None = None,
    ) -> np.ndarray:
        arr = _as_2d_array(x, self.dim, np.dtype("float32"))
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.int64)
        arr_norm = np.ascontiguousarray(_l2_normalize(arr), dtype=np.float32)
        ids = self._register_items(n, labels)
        self.index.add(arr_norm)
        return ids

    def remove(self, ids: Sequence[int] | np.ndarray) -> None:
        # IndexHNSWFlat does not support in-place removal; mask tombstones in IDSelectorBitmap.
        self._validate_ids_and_mark_dead(ids)

    def _search_with_mask(
        self, q_norm: np.ndarray, k: int, mask: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        ef = max(self.ef_search, k)
        if mask is None:
            params = faiss.SearchParametersHNSW(efSearch=ef)
            D, I = self.index.search(q_norm, k, params=params)
        else:
            n_total = mask.shape[0]
            bitmap = np.ascontiguousarray(np.packbits(mask, bitorder="little"))
            sel = faiss.IDSelectorBitmap(n_total, faiss.swig_ptr(bitmap))
            params = faiss.SearchParametersHNSW(efSearch=ef, sel=sel)
            D, I = self.index.search(q_norm, k, params=params)
        scores = D.astype(np.float32, copy=True)
        indices = I.astype(np.int64, copy=False)
        scores[indices == -1] = -np.inf
        return scores, indices

    def _record_shortfalls(
        self, indices: np.ndarray, k: int, m_matching: int
    ) -> None:
        n_valid = np.sum(indices >= 0, axis=1)
        short = n_valid < k
        self.n_short_results += int(np.sum(short))
        expected = min(k, m_matching)
        self.n_dead_ends += int(np.sum(n_valid < expected))

    def search(
        self,
        q: np.ndarray,
        k: int = 10,
        labels: Any = None,
        filter: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        q_arr = _as_2d_array(q, self.dim, np.dtype("float32"))
        n_queries = q_arr.shape[0]
        score_dtype = np.dtype("float32")
        if n_queries == 0 or k == 0:
            return self._empty_results(n_queries, k, score_dtype)

        self.n_queries_total += n_queries
        if self._live_count == 0:
            self.n_short_results += n_queries
            return self._empty_results(n_queries, k, score_dtype)

        q_norm = np.ascontiguousarray(_l2_normalize(q_arr), dtype=np.float32)
        is_uniform, label_specs = _resolve_query_label_specs(labels, n_queries)
        id_pred = _make_id_predicate(filter)
        has_tombstones = self._live_count < self.total_count

        if is_uniform:
            if not has_tombstones and label_specs[0] is None and id_pred is None:
                scores, indices = self._search_with_mask(q_norm, k, None)
                self._record_shortfalls(indices, k, self._live_count)
                return scores, indices

            mask = _build_allowed_mask(
                self._live, self._labels, label_specs[0], id_pred
            )
            m_matching = int(np.count_nonzero(mask))
            if m_matching == 0:
                self.n_short_results += n_queries
                return self._empty_results(n_queries, k, score_dtype)
            scores, indices = self._search_with_mask(q_norm, k, mask)
            self._record_shortfalls(indices, k, m_matching)
            return scores, indices

        out_scores, out_indices = self._empty_results(n_queries, k, score_dtype)
        # Group queries with identical hashable label specs to avoid rebuilding bitmaps.
        grouped: dict[Any, list[int]] = {}
        unhashable_indices: list[int] = []
        for i, spec in enumerate(label_specs):
            key = frozenset(spec) if isinstance(spec, set) else spec
            try:
                hash(key)
                grouped.setdefault(key, []).append(i)
            except TypeError:
                unhashable_indices.append(i)

        def _run_group(q_idxs: list[int], spec: Any) -> None:
            mask = _build_allowed_mask(self._live, self._labels, spec, id_pred)
            m_matching = int(np.count_nonzero(mask))
            if m_matching == 0:
                self.n_short_results += len(q_idxs)
                return
            s_sub, i_sub = self._search_with_mask(q_norm[q_idxs], k, mask)
            self._record_shortfalls(i_sub, k, m_matching)
            out_scores[q_idxs] = s_sub
            out_indices[q_idxs] = i_sub

        for key, q_idxs in grouped.items():
            _run_group(q_idxs, key)
        for idx in unhashable_indices:
            _run_group([idx], label_specs[idx])

        return out_scores, out_indices


__all__ = [
    "ExactFlatIndex",
    "HnswlibFilteredIndex",
    "FaissFilteredHNSWIndex",
]
