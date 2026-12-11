"""CUDA `certex` (hpdic/libcertex) drop-in adapter for zarc-code.

Wraps `certex.Index` with the same `add`/`remove`/`search`/`search_with_stats`
interface as `CertifiedExclusionIndex`, maintaining an external-key to
sequential internal `int64` ID mapping and clean cosine similarity handling.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .certified_exclusion import SearchStats, _normalize_rows_f32

try:
    import certex  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - CUDA-only package
    certex = None  # type: ignore[assignment]


_INSTALL_INSTRUCTIONS = (
    "The `certex` CUDA package (hpdic/libcertex) is not installed.\n"
    "CUDA `certex` requires Linux x86-64 with CUDA 12.9 and an NVIDIA GPU (SM >= 8.0).\n"
    "Install PyTorch cu129 and certex via:\n"
    "  pip install torch --index-url https://download.pytorch.org/whl/cu129\n"
    "  pip install certex"
)


def _require_certex() -> Any:
    if certex is None:
        raise ImportError(_INSTALL_INSTRUCTIONS)
    return certex


class CertexCodeIndex:
    """Drop-in wrapper around `certex.Index` matching `CertifiedExclusionIndex`."""

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        width: int | str = "auto",
        anchor_stride: int = 16,
        partition_labels: bool = True,
        seed: int = 0,
        device: str = "cuda",
    ) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if metric not in {"cosine", "l2", "ip"}:
            raise ValueError(f"metric must be 'cosine', 'l2', or 'ip', got {metric!r}")

        cx = _require_certex()

        self._dim = int(dim)
        self._metric = metric
        self._anchor_stride = int(anchor_stride)
        self._partition_labels = bool(partition_labels)
        self._seed = int(seed)
        self._device = device

        if width == "auto":
            self._width = min(self._dim, 128) if self._dim >= 256 else min(self._dim, 64)
        else:
            self._width = int(width)

        # `certex.Index` uses squared L2 on unit-normalized vectors for cosine,
        # or native metric if supported.
        cx_metric = "l2" if metric == "cosine" else metric
        self._index = cx.Index(
            dim=self._dim,
            metric=cx_metric,
            width=self._width,
            anchor_stride=self._anchor_stride,
            partition_labels=self._partition_labels,
            seed=self._seed,
            device=self._device,
        )

        self._next_internal_id: int = 0
        self._ext_to_int: dict[int, int] = {}
        self._int_to_ext: list[int] = []
        self._removed: list[bool] = []
        self._labels: list[int] = []

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def metric(self) -> str:
        return self._metric

    @property
    def width(self) -> int:
        return self._width

    @property
    def n_total(self) -> int:
        return self._next_internal_id

    @property
    def n_live(self) -> int:
        return sum(1 for r in self._removed if not r)

    def add(
        self,
        x: np.ndarray,
        labels: np.ndarray | None = None,
        keys: np.ndarray | None = None,
    ) -> np.ndarray:
        """Add vectors to the CUDA certex index, returning external int64 IDs."""
        x_arr = np.asarray(x, dtype=np.float32)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if x_arr.ndim != 2 or x_arr.shape[1] != self._dim:
            raise ValueError(f"Expected shape (n, {self._dim}), got {x_arr.shape}")

        n_new = x_arr.shape[0]
        if n_new == 0:
            return np.empty(0, dtype=np.int64)

        if keys is None:
            ext_ids = np.arange(
                self._next_internal_id, self._next_internal_id + n_new, dtype=np.int64
            )
        else:
            ext_ids = np.asarray(keys, dtype=np.int64).ravel()
            if ext_ids.shape[0] != n_new:
                raise ValueError(f"keys length {ext_ids.shape[0]} != n {n_new}")
            for k_id in ext_ids.tolist():
                if k_id in self._ext_to_int:
                    raise ValueError(f"Duplicate external key: {k_id}")

        if labels is None:
            lbl_arr = np.full(n_new, -1, dtype=np.int64)
        else:
            lbl_arr = np.asarray(labels, dtype=np.int64).ravel()
            if lbl_arr.shape[0] != n_new:
                raise ValueError(f"labels length {lbl_arr.shape[0]} != n {n_new}")

        x_work = _normalize_rows_f32(x_arr) if self._metric == "cosine" else np.ascontiguousarray(x_arr)

        if labels is not None:
            self._index.add(x_work, labels=lbl_arr)
        else:
            self._index.add(x_work)

        for offset, ext_id in enumerate(ext_ids.tolist()):
            internal_id = self._next_internal_id + offset
            self._ext_to_int[ext_id] = internal_id
            self._int_to_ext.append(ext_id)
            self._removed.append(False)
            self._labels.append(int(lbl_arr[offset]))

        self._next_internal_id += n_new
        return ext_ids

    def remove(self, ids: np.ndarray | list[int] | int) -> None:
        """Remove vectors by external ID."""
        id_arr = np.atleast_1d(np.asarray(ids, dtype=np.int64)).ravel()
        internal_ids: list[int] = []
        for ext_id in id_arr.tolist():
            internal_id = self._ext_to_int.get(ext_id)
            if internal_id is not None and not self._removed[internal_id]:
                self._removed[internal_id] = True
                internal_ids.append(internal_id)
        if internal_ids:
            self._index.remove(np.asarray(internal_ids, dtype=np.int64))

    def search(
        self,
        xq: np.ndarray,
        k: int = 10,
        query_labels: np.ndarray | None = None,
        filter: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search exact k-nearest neighbors via CUDA certex."""
        scores, indices, _ = self.search_with_stats(
            xq, k=k, query_labels=query_labels, filter=filter
        )
        return scores, indices

    def search_with_stats(
        self,
        xq: np.ndarray,
        k: int = 10,
        query_labels: np.ndarray | None = None,
        filter: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, SearchStats]:
        """Search exact k-nearest neighbors via CUDA certex with SearchStats."""
        t0 = time.perf_counter()
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")

        xq_arr = np.asarray(xq, dtype=np.float32)
        if xq_arr.ndim == 1:
            xq_arr = xq_arr[None, :]
        if xq_arr.ndim != 2 or xq_arr.shape[1] != self._dim:
            raise ValueError(f"Expected query shape (nq, {self._dim}), got {xq_arr.shape}")

        nq = xq_arr.shape[0]
        q_work = _normalize_rows_f32(xq_arr) if self._metric == "cosine" else np.ascontiguousarray(xq_arr)

        kwargs: dict[str, Any] = {}
        if query_labels is not None:
            kwargs["query_labels"] = np.asarray(query_labels, dtype=np.int64)
        if filter is not None:
            kwargs["filter"] = np.asarray(filter, dtype=bool)

        raw_scores, raw_indices = self._index.search(q_work, k, **kwargs)
        raw_scores = np.asarray(raw_scores, dtype=np.float32)
        raw_indices = np.asarray(raw_indices, dtype=np.int64)

        out_indices = np.full((nq, k), -1, dtype=np.int64)
        valid = raw_indices >= 0
        if np.any(valid):
            int_to_ext_arr = np.asarray(self._int_to_ext, dtype=np.int64)
            out_indices[valid] = int_to_ext_arr[raw_indices[valid]]

        if self._metric == "cosine":
            # Convert squared L2 on unit vectors (D = 2 - 2*cos) to cosine similarity.
            out_scores = np.where(valid, 1.0 - 0.5 * raw_scores, -np.inf).astype(np.float32)
        else:
            out_scores = raw_scores

        total_ms = (time.perf_counter() - t0) * 1000.0
        n_cand = nq * self.n_live
        stats = SearchStats(
            n_queries=nq,
            n_candidates_total=n_cand,
            mean_survivors=float("nan"),
            mean_verified=float("nan"),
            survivor_rate=float("nan"),
            verified_rate=float("nan"),
            pruned_rate=float("nan"),
            screen_ms=float("nan"),
            verify_ms=float("nan"),
            total_ms=total_ms,
            backend="cuda-certex",
        )
        return out_scores, out_indices, stats
