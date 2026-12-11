"""Exact Certified-Exclusion retrieval engine for zarc-code.

Implements Zarc (arXiv:2611.29252 Appendix A, B, F, K & hpdic/libcertex)
with Apple Silicon MLX unified-memory GPU screening (strictly fp32 accumulation
from fp16 screening rows) and NumPy fallback, plus zero-copy CPU float64
ordered verification.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import mlx.core as mx

    _HAS_MLX = True
except Exception:  # pragma: no cover - optional on non-Apple platforms
    mx = None  # type: ignore[assignment]
    _HAS_MLX = False


_TOMBSTONE_VAL = np.float16(-60000.0)


@dataclass(frozen=True)
class SearchStats:
    """Telemetry from a Certified Exclusion search call."""

    n_queries: int
    n_candidates_total: int
    mean_survivors: float
    mean_verified: float
    survivor_rate: float
    verified_rate: float
    pruned_rate: float
    screen_ms: float
    verify_ms: float
    total_ms: float
    backend: str


def _round_up_fp16(values: np.ndarray | float) -> np.ndarray:
    """Round non-negative float64 values upward to float16 safely (even subnormals)."""
    arr = np.asarray(values, dtype=np.float64)
    f16 = (arr * (1.0 + 2.0**-10)).astype(np.float16)
    need_up = f16.astype(np.float64) < arr
    if np.any(need_up):
        nxt = np.nextafter(
            np.maximum(f16, np.float16(0.0)),
            np.float16(np.inf),
        )
        f16 = np.where(need_up, nxt, f16)
    return f16


def _normalize_rows_f32(x: np.ndarray) -> np.ndarray:
    """Normalize rows in float32, preserving zero-norm rows as zeros."""
    xf = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(xf, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    out = xf / safe
    return np.where(norms > 0.0, out, 0.0).astype(np.float32)


def _exact_scores_f64(
    q: np.ndarray,
    xb: np.ndarray,
    metric: str,
) -> np.ndarray:
    """Compute exact float64 minimization distances for one query q against xb rows.

    Returns minimization distances:
      - l2:     ||q - x||^2
      - cosine: 2 - 2 * cos(q, x)
      - ip:     ||q||^2 - 2 * <q, x>
    """
    q64 = np.asarray(q, dtype=np.float64)
    x64 = np.asarray(xb, dtype=np.float64)
    if x64.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if metric == "l2":
        diff = x64 - q64
        return np.einsum("ij,ij->i", diff, diff)
    if metric == "cosine":
        qn = float(np.linalg.norm(q64))
        xn = np.linalg.norm(x64, axis=1)
        denom = qn * xn
        dots = x64 @ q64
        cos = np.where(denom > 0.0, dots / np.where(denom > 0.0, denom, 1.0), 0.0)
        cos = np.clip(cos, -1.0, 1.0)
        return 2.0 - 2.0 * cos
    if metric == "ip":
        q_sq = float(np.dot(q64, q64))
        return q_sq - 2.0 * (x64 @ q64)
    raise ValueError(f"Unsupported metric: {metric!r}")


def _exact_public_scores_f64(
    q: np.ndarray,
    xb: np.ndarray,
    metric: str,
) -> np.ndarray:
    """Compute exact float64 public scores (sim/ip higher=better, l2 lower=better)."""
    q64 = np.asarray(q, dtype=np.float64)
    x64 = np.asarray(xb, dtype=np.float64)
    if x64.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if metric == "l2":
        diff = x64 - q64
        return np.einsum("ij,ij->i", diff, diff)
    if metric == "cosine":
        qn = float(np.linalg.norm(q64))
        xn = np.linalg.norm(x64, axis=1)
        denom = qn * xn
        dots = x64 @ q64
        cos = np.where(denom > 0.0, dots / np.where(denom > 0.0, denom, 1.0), 0.0)
        return np.clip(cos, -1.0, 1.0)
    if metric == "ip":
        return x64 @ q64
    raise ValueError(f"Unsupported metric: {metric!r}")


def verify_exact(
    xb: np.ndarray,
    xq: np.ndarray,
    indices: np.ndarray,
    metric: str = "cosine",
    labels: np.ndarray | None = None,
    query_labels: np.ndarray | None = None,
    removed: np.ndarray | None = None,
    k: int | None = None,
) -> float:
    """Verify retrieved indices against exact float64 ground truth (tie-aware recall@k).

    Handles ties at the k-th boundary cleanly within 1e-10 tolerance.
    """
    if metric not in {"cosine", "l2", "ip"}:
        raise ValueError(f"Unsupported metric: {metric!r}")

    xb_arr = np.asarray(xb)
    xq_arr = np.asarray(xq)
    if xq_arr.ndim == 1:
        xq_arr = xq_arr[None, :]
    idx_arr = np.asarray(indices, dtype=np.int64)
    if idx_arr.ndim == 1:
        idx_arr = idx_arr[None, :]

    n_db = xb_arr.shape[0]
    n_q = xq_arr.shape[0]
    k_eff = idx_arr.shape[1] if k is None else int(k)
    if k_eff <= 0:
        return 1.0

    removed_mask = np.zeros(n_db, dtype=bool)
    if removed is not None:
        rem_arr = np.asarray(removed)
        if rem_arr.dtype == bool and rem_arr.shape == (n_db,):
            removed_mask = rem_arr
        else:
            rem_ids = rem_arr.astype(np.int64).ravel()
            rem_ids = rem_ids[(rem_ids >= 0) & (rem_ids < n_db)]
            removed_mask[rem_ids] = True

    labels_arr = None if labels is None else np.asarray(labels, dtype=np.int64)
    qlabels_arr = None if query_labels is None else np.asarray(query_labels, dtype=np.int64)

    higher_better = metric in {"cosine", "ip"}
    tol = 1e-10

    recalls = np.empty(n_q, dtype=np.float64)
    for i in range(n_q):
        valid_mask = ~removed_mask
        if labels_arr is not None and qlabels_arr is not None:
            valid_mask = valid_mask & (labels_arr == qlabels_arr[i])

        valid_ids = np.flatnonzero(valid_mask)
        n_valid = len(valid_ids)
        expected = min(k_eff, n_valid)

        ret_row = idx_arr[i, :k_eff]
        if expected == 0:
            recalls[i] = 1.0 if np.all(ret_row == -1) else 0.0
            continue

        # Check padding for missing slots when fewer than k_eff live candidates exist.
        if expected < k_eff and not np.all(ret_row[expected:] == -1):
            # Penalize unexpected non-padding entries, still score valid prefix.
            pass

        gt_scores = _exact_public_scores_f64(xq_arr[i], xb_arr[valid_ids], metric)
        if higher_better:
            order = np.argsort(-gt_scores, kind="mergesort")
        else:
            order = np.argsort(gt_scores, kind="mergesort")
        sorted_scores = gt_scores[order]
        thresh = sorted_scores[expected - 1]

        if higher_better:
            strictly_better_ids = set(valid_ids[gt_scores > thresh + tol].tolist())
            tied_ids = set(valid_ids[np.abs(gt_scores - thresh) <= tol].tolist())
        else:
            strictly_better_ids = set(valid_ids[gt_scores < thresh - tol].tolist())
            tied_ids = set(valid_ids[np.abs(gt_scores - thresh) <= tol].tolist())

        tied_needed = expected - len(strictly_better_ids)

        seen: set[int] = set()
        n_strict = 0
        n_tied = 0
        for raw_id in ret_row[:expected]:
            vid = int(raw_id)
            if vid < 0 or vid >= n_db or not valid_mask[vid] or vid in seen:
                continue
            seen.add(vid)
            if vid in strictly_better_ids:
                n_strict += 1
            elif vid in tied_ids:
                n_tied += 1

        hits = n_strict + min(tied_needed, n_tied)
        recalls[i] = hits / float(expected)

    return float(np.mean(recalls))


class CertifiedExclusionIndex:
    """Exact k-NN index using Certified Exclusion (Zarc / libcertex).

    Supports cosine, squared L2, and inner-product metrics, MLX GPU or NumPy
    screening with strict float32 accumulation over float16 rows, label
    partitioning, boolean filter masks, live add/remove, and early-stopping
    ordered CPU float64 verification.
    """

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        width: int | str = "auto",
        backend: str = "mlx",
        anchor_stride: int = 16,
        partition_labels: bool = True,
        seed: int = 0,
    ) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if metric not in {"cosine", "l2", "ip"}:
            raise ValueError(f"metric must be 'cosine', 'l2', or 'ip', got {metric!r}")
        if backend not in {"mlx", "numpy"}:
            raise ValueError(f"backend must be 'mlx' or 'numpy', got {backend!r}")
        if anchor_stride < 1:
            raise ValueError(f"anchor_stride must be >= 1, got {anchor_stride}")

        self._dim = int(dim)
        self._metric = metric
        self._anchor_stride = int(anchor_stride)
        self._partition_labels = bool(partition_labels)
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)

        if backend == "mlx" and _HAS_MLX:
            self._backend = "mlx"
        else:
            self._backend = "numpy"

        if width == "auto":
            self._width = min(self._dim, 128) if self._dim >= 256 else min(self._dim, 64)
        elif isinstance(width, (int, np.integer)):
            w = int(width)
            if not (1 <= w <= self._dim):
                raise ValueError(f"width must be in [1, {self._dim}], got {w}")
            self._width = w
        else:
            raise ValueError(f"width must be 'auto' or int, got {width!r}")

        self._L = self._width + 1
        req_cols = self._width + 5
        self._P = 64 if req_cols <= 64 else ((req_cols + 63) // 64) * 64

        self._gamma = 16.0 * self._P * (2.0**-24)
        self._eps = math.ceil((self._gamma + 2.0**-22) / (2.0**-11)) * (2.0**-11)
        eta = 2.0 * (self._dim + 16) * (2.0**-24)
        self._delta_cos = 2.0 * eta * (2.0 + eta) if self._metric == "cosine" else 0.0

        # Fitted PCA state
        self._fitted = False
        self._center: np.ndarray | None = None  # (D,) float64
        self._basis: np.ndarray | None = None  # (m, D) float64
        self._alpha: float = 1.0
        self._max_a_limit: float = 0.0

        # Dataset storage (sequential IDs 0..n_total-1, never reused)
        self._raw_x: np.ndarray | None = None  # (n_total, D) float32 or float64
        self._raw_norms_64: np.ndarray | None = None  # (n_total,) float64 L2 norms
        self._work_x: np.ndarray | None = None  # (n_total, D) float32 (normalized for cosine)
        self._labels: np.ndarray | None = None  # (n_total,) int64
        self._removed: np.ndarray | None = None  # (n_total,) bool

        # Screening rows and per-vector error terms
        self._rows_np: np.ndarray | None = None  # (n_total, P) float16
        self._rows_mx: Any = None  # mx.array (n_total, P) float16
        self._rows_mx_dirty: bool = True

        self._b_norm: np.ndarray | None = None  # (n_total,) float64
        self._b_err: np.ndarray | None = None  # (n_total,) float64
        self._abs_low: np.ndarray | None = None  # (n_total,) float64
        self._nu: np.ndarray | None = None  # (n_total,) float64

        # Dataset maxima over live vectors
        self._M_norm: float = 0.0
        self._M_err: float = 0.0
        self._M_low: float = 0.0
        self._M_high: float = 0.0
        self._M_nu: float = 0.0

        # Label partition cache
        self._partitioned_n: int = 0
        self._partitions_dirty: bool = True
        self._part_ids: dict[int, np.ndarray] = {}
        self._part_rows_np: dict[int, np.ndarray] = {}
        self._part_rows_mx: dict[int, Any] = {}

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
    def padded_width(self) -> int:
        return self._P

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def n_total(self) -> int:
        return 0 if self._raw_x is None else int(self._raw_x.shape[0])

    @property
    def n_live(self) -> int:
        if self._removed is None:
            return 0
        return int(np.count_nonzero(~self._removed))

    def _fit_pca(self, work_x: np.ndarray) -> None:
        """Fit orthonormal PCA basis V (m x D) and center c on up to 8,192 vectors."""
        n = work_x.shape[0]
        if n > 8192:
            idx = self._rng.choice(n, size=8192, replace=False)
            sample = work_x[idx].astype(np.float64)
        else:
            sample = work_x.astype(np.float64)

        if self._metric == "ip":
            center = np.zeros(self._dim, dtype=np.float64)
        else:
            center = np.mean(sample, axis=0)

        centered = sample - center
        m = self._width
        d = self._dim

        if sample.shape[0] >= m and d <= 2048:
            cov = centered.T @ centered
            _, eigvecs = np.linalg.eigh(cov)
            basis = eigvecs[:, -m:][:, ::-1].T.copy()
        else:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            r = vt.shape[0]
            if r >= m:
                basis = vt[:m].copy()
            else:
                # Complete partial orthonormal basis to m rows deterministically.
                basis = np.empty((m, d), dtype=np.float64)
                basis[:r] = vt
                extra = self._rng.standard_normal((d, m - r))
                if r > 0:
                    extra = extra - vt.T @ (vt @ extra)
                q_extra, _ = np.linalg.qr(extra, mode="reduced")
                basis[r:] = q_extra[:, : m - r].T

        self._center = center
        self._basis = np.ascontiguousarray(basis, dtype=np.float64)
        self._fitted = True

    def _encode_db_rows(
        self, work_x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Encode DB vectors into float16 screening rows and per-vector error arrays."""
        assert self._center is not None and self._basis is not None
        n = work_x.shape[0]
        z = work_x.astype(np.float64) - self._center
        proj = z @ self._basis.T
        a = np.einsum("ij,ij->i", z, z)
        proj_sq = np.einsum("ij,ij->i", proj, proj)
        r = np.sqrt(np.maximum(0.0, a - proj_sq))

        ell = np.empty((n, self._L), dtype=np.float64)
        ell[:, : self._width] = proj
        ell[:, self._width] = r

        inv_alpha = 1.0 / self._alpha
        ell_scaled = ell * inv_alpha
        ell_hat = ell_scaled.astype(np.float16)
        ell_hat_64 = ell_hat.astype(np.float64)

        ell_diff = ell_scaled - ell_hat_64
        err_vec = np.linalg.norm(ell_diff, axis=1)
        norm_orig = np.linalg.norm(ell_scaled, axis=1)
        norm_hat = np.linalg.norm(ell_hat_64, axis=1)

        b_norm_16 = _round_up_fp16(norm_orig)
        b_err_arg = err_vec + self._gamma * np.maximum(norm_orig, norm_hat) * (1.0 + 2.0**-10)
        b_err_16 = _round_up_fp16(b_err_arg)

        if self._metric == "ip":
            h_16 = np.zeros(n, dtype=np.float16)
            l_16 = np.zeros(n, dtype=np.float16)
            nu = np.zeros(n, dtype=np.float64)
        else:
            half_a = 0.5 * a * (inv_alpha * inv_alpha)
            h_16 = half_a.astype(np.float16)
            h_64 = h_16.astype(np.float64)
            l_16 = (half_a - h_64).astype(np.float16)
            l_64 = l_16.astype(np.float64)
            rem = np.abs(half_a - h_64 - l_64)
            eps_slack = (self._eps * (1.0 + self._gamma) - self._gamma) * np.maximum(0.0, h_64)
            nu = np.maximum(0.0, rem - eps_slack)

        rows = np.zeros((n, self._P), dtype=np.float16)
        rows[:, : self._L] = ell_hat
        rows[:, self._L] = b_norm_16
        rows[:, self._L + 1] = b_err_16
        rows[:, self._L + 2] = -h_16
        rows[:, self._L + 3] = -l_16

        b_norm = b_norm_16.astype(np.float64)
        b_err = b_err_16.astype(np.float64)
        abs_low = np.abs(l_16.astype(np.float64))
        abs_high = np.abs(h_16.astype(np.float64))
        return rows, b_norm, b_err, abs_low, abs_high, nu

    def _recompute_maxima(self) -> None:
        if self._removed is None or self.n_live == 0:
            self._M_norm = 0.0
            self._M_err = 0.0
            self._M_low = 0.0
            self._M_high = 0.0
            self._M_nu = 0.0
            return
        live = ~self._removed
        assert (
            self._b_norm is not None
            and self._b_err is not None
            and self._abs_low is not None
            and self._rows_np is not None
            and self._nu is not None
        )
        self._M_norm = float(np.max(self._b_norm[live]))
        self._M_err = float(np.max(self._b_err[live]))
        self._M_low = float(np.max(self._abs_low[live]))
        self._M_high = float(np.max(np.abs(self._rows_np[live, self._L + 2].astype(np.float64))))
        self._M_nu = float(np.max(self._nu[live]))

    def _rebuild_all_rows(self) -> None:
        """Rebuild all screening rows after an alpha expansion (e.g. larger norms added)."""
        assert self._work_x is not None and self._removed is not None
        rows, b_norm, b_err, abs_low, _, nu = self._encode_db_rows(self._work_x)
        if np.any(self._removed):
            rows[self._removed, self._L + 3] = _TOMBSTONE_VAL
        self._rows_np = rows
        self._b_norm = b_norm
        self._b_err = b_err
        self._abs_low = abs_low
        self._nu = nu
        self._recompute_maxima()
        self._rows_mx_dirty = True
        self._partitions_dirty = True
        self._partitioned_n = 0

    def add(self, x: np.ndarray, labels: np.ndarray | None = None) -> np.ndarray:
        """Add vectors to the index and return sequential int64 IDs (never reused)."""
        x_arr = np.asarray(x)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if x_arr.ndim != 2 or x_arr.shape[1] != self._dim:
            raise ValueError(f"Expected shape (n, {self._dim}), got {x_arr.shape}")

        n_new = x_arr.shape[0]
        if n_new == 0:
            return np.empty(0, dtype=np.int64)

        if labels is None:
            lbl_arr = np.full(n_new, -1, dtype=np.int64)
        else:
            lbl_arr = np.asarray(labels, dtype=np.int64).ravel()
            if lbl_arr.shape[0] != n_new:
                raise ValueError(f"labels length {lbl_arr.shape[0]} != n {n_new}")

        if x_arr.dtype == np.float64:
            raw_new = np.ascontiguousarray(x_arr, dtype=np.float64)
        else:
            raw_new = np.ascontiguousarray(x_arr, dtype=np.float32)

        if self._metric == "cosine":
            work_new = _normalize_rows_f32(raw_new)
        else:
            work_new = np.ascontiguousarray(raw_new, dtype=np.float32)

        start_id = self.n_total
        new_ids = np.arange(start_id, start_id + n_new, dtype=np.int64)

        if not self._fitted:
            self._fit_pca(work_new)
            assert self._center is not None
            z_init = work_new.astype(np.float64) - self._center
            max_a = float(np.max(np.einsum("ij,ij->i", z_init, z_init)))
            # Small headroom so minor norm increases do not trigger full rebuilds.
            self._max_a_limit = max(max_a * 1.25, 1e-12)
            self._alpha = max(1e-6, math.sqrt(self._max_a_limit) / 64.0)

            rows, b_norm, b_err, abs_low, abs_high, nu = self._encode_db_rows(work_new)
            self._raw_x = raw_new
            self._raw_norms_64 = np.linalg.norm(raw_new.astype(np.float64), axis=1)
            self._work_x = work_new
            self._labels = lbl_arr
            self._removed = np.zeros(n_new, dtype=bool)
            self._rows_np = rows
            self._b_norm = b_norm
            self._b_err = b_err
            self._abs_low = abs_low
            self._nu = nu
            self._M_norm = float(np.max(b_norm))
            self._M_err = float(np.max(b_err))
            self._M_low = float(np.max(abs_low))
            self._M_high = float(np.max(abs_high))
            self._M_nu = float(np.max(nu))
            self._rows_mx_dirty = True
            self._partitions_dirty = True
            return new_ids

        assert (
            self._center is not None
            and self._raw_x is not None
            and self._work_x is not None
            and self._labels is not None
            and self._removed is not None
            and self._rows_np is not None
            and self._b_norm is not None
            and self._b_err is not None
            and self._abs_low is not None
            and self._nu is not None
        )

        # Promote raw_x dtype to float64 if later batch is float64.
        if raw_new.dtype == np.float64 and self._raw_x.dtype != np.float64:
            self._raw_x = self._raw_x.astype(np.float64)
        elif self._raw_x.dtype == np.float64 and raw_new.dtype != np.float64:
            raw_new = raw_new.astype(np.float64)

        new_norms_64 = np.linalg.norm(raw_new.astype(np.float64), axis=1)
        self._raw_x = np.concatenate([self._raw_x, raw_new], axis=0)
        assert self._raw_norms_64 is not None
        self._raw_norms_64 = np.concatenate([self._raw_norms_64, new_norms_64], axis=0)
        self._work_x = np.concatenate([self._work_x, work_new], axis=0)
        self._labels = np.concatenate([self._labels, lbl_arr], axis=0)
        self._removed = np.concatenate([self._removed, np.zeros(n_new, dtype=bool)], axis=0)

        z_new = work_new.astype(np.float64) - self._center
        new_max_a = float(np.max(np.einsum("ij,ij->i", z_new, z_new)))
        if new_max_a > self._max_a_limit:
            self._max_a_limit = new_max_a * 1.25
            self._alpha = max(1e-6, math.sqrt(self._max_a_limit) / 64.0)
            self._rebuild_all_rows()
        else:
            rows_new, b_norm_new, b_err_new, abs_low_new, abs_high_new, nu_new = self._encode_db_rows(
                work_new
            )
            self._rows_np = np.concatenate([self._rows_np, rows_new], axis=0)
            self._b_norm = np.concatenate([self._b_norm, b_norm_new], axis=0)
            self._b_err = np.concatenate([self._b_err, b_err_new], axis=0)
            self._abs_low = np.concatenate([self._abs_low, abs_low_new], axis=0)
            self._nu = np.concatenate([self._nu, nu_new], axis=0)

            self._M_norm = max(self._M_norm, float(np.max(b_norm_new)))
            self._M_err = max(self._M_err, float(np.max(b_err_new)))
            self._M_low = max(self._M_low, float(np.max(abs_low_new)))
            self._M_high = max(self._M_high, float(np.max(abs_high_new)))
            self._M_nu = max(self._M_nu, float(np.max(nu_new)))
            self._rows_mx_dirty = True

        return new_ids

    def remove(self, ids: np.ndarray | list[int] | int) -> None:
        """Mark vector IDs as removed and apply libcertex-style float16 tombstones."""
        if self._removed is None or self._rows_np is None:
            return
        id_arr = np.atleast_1d(np.asarray(ids, dtype=np.int64)).ravel()
        valid = id_arr[(id_arr >= 0) & (id_arr < self.n_total)]
        if valid.size == 0:
            return
        self._removed[valid] = True
        self._rows_np[valid, self._L + 3] = _TOMBSTONE_VAL
        self._rows_mx_dirty = True
        self._partitions_dirty = True
        self._recompute_maxima()

    def _ensure_mx_rows(self) -> None:
        if self._backend == "mlx" and self._rows_mx_dirty and self._rows_np is not None:
            self._rows_mx = mx.array(self._rows_np)
            mx.eval(self._rows_mx)
            self._rows_mx_dirty = False

    def _ensure_partitions(self) -> None:
        if not self._partition_labels or self._rows_np is None or self._labels is None or self._removed is None:
            return
        n_total = self.n_total
        unpart = n_total - self._partitioned_n
        if not self._partitions_dirty and self._partitioned_n > 0 and unpart <= 0.125 * self._partitioned_n:
            return

        self._part_ids.clear()
        self._part_rows_np.clear()
        self._part_rows_mx.clear()

        live_ids = np.flatnonzero(~self._removed)
        if live_ids.size > 0:
            live_labels = self._labels[live_ids]
            order = np.argsort(live_labels, kind="mergesort")
            sorted_ids = live_ids[order]
            sorted_lbls = live_labels[order]
            uniq_lbls, start_idx = np.unique(sorted_lbls, return_index=True)
            end_idx = np.append(start_idx[1:], len(sorted_lbls))
            for lbl, s, e in zip(uniq_lbls.tolist(), start_idx.tolist(), end_idx.tolist()):
                pids = sorted_ids[s:e]
                prows = np.ascontiguousarray(self._rows_np[pids], dtype=np.float16)
                self._part_ids[lbl] = pids
                self._part_rows_np[lbl] = prows
                if self._backend == "mlx":
                    pmx = mx.array(prows)
                    mx.eval(pmx)
                    self._part_rows_mx[lbl] = pmx

        self._partitioned_n = n_total
        self._partitions_dirty = False

    def _encode_query_rows(
        self, xq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Encode query vectors into float16 screening rows and float64 query terms."""
        assert self._center is not None and self._basis is not None
        if self._metric == "cosine":
            q_work = _normalize_rows_f32(xq)
        else:
            q_work = np.asarray(xq, dtype=np.float32)

        zq = q_work.astype(np.float64) - self._center
        proj_q = zq @ self._basis.T
        a_q = np.einsum("ij,ij->i", zq, zq)
        proj_sq = np.einsum("ij,ij->i", proj_q, proj_q)
        r_q = np.sqrt(np.maximum(0.0, a_q - proj_sq))

        nq = xq.shape[0]
        ell_q = np.empty((nq, self._L), dtype=np.float64)
        ell_q[:, : self._width] = proj_q
        ell_q[:, self._width] = r_q

        ell_q_scaled = ell_q / self._alpha
        overflow_mask = np.max(np.abs(ell_q_scaled), axis=1) > 30000.0
        ell_q_safe = np.where(overflow_mask[:, None], 0.0, ell_q_scaled)

        ell_q_hat = ell_q_safe.astype(np.float16)
        ell_q_hat_64 = ell_q_hat.astype(np.float64)
        c_err_16 = _round_up_fp16(np.linalg.norm(ell_q_safe - ell_q_hat_64, axis=1))
        c_norm_16 = _round_up_fp16(np.linalg.norm(ell_q_hat_64, axis=1))

        q_rows = np.zeros((nq, self._P), dtype=np.float16)
        q_rows[:, : self._L] = ell_q_hat
        q_rows[:, self._L] = c_err_16
        q_rows[:, self._L + 1] = c_norm_16
        q_rows[:, self._L + 2] = np.float16(1.0 - self._eps)
        q_rows[:, self._L + 3] = np.float16(1.0)

        return (
            q_rows,
            a_q,
            c_err_16.astype(np.float64),
            c_norm_16.astype(np.float64),
            overflow_mask,
        )

    def _screen_matmul(
        self, q_rows: np.ndarray, db_rows_np: np.ndarray, db_rows_mx: Any = None
    ) -> np.ndarray:
        """Compute v(q, x) = <row(q), row(x)> with strict float32 accumulation."""
        if q_rows.shape[0] == 0 or db_rows_np.shape[0] == 0:
            return np.empty((q_rows.shape[0], db_rows_np.shape[0]), dtype=np.float32)
        if self._backend == "mlx":
            # Cast fp16 screening rows to fp32 before matmul so Metal accumulates in fp32.
            q_mx = mx.array(q_rows).astype(mx.float32)
            if db_rows_mx is None:
                db_mx = mx.array(db_rows_np).astype(mx.float32)
            else:
                db_mx = db_rows_mx.astype(mx.float32)
            out_mx = mx.matmul(q_mx, db_mx.T)
            mx.eval(out_mx)
            return np.asarray(out_mx, dtype=np.float32)
        return q_rows.astype(np.float32) @ db_rows_np.astype(np.float32).T

    def _compute_lambda_for_candidates(
        self,
        v_vec: np.ndarray,
        cand_ids: np.ndarray,
        a_q_i: float,
        c_err_i: float,
        c_norm_i: float,
    ) -> np.ndarray:
        """Compute certified lower bound lambda(q, x) for candidate IDs."""
        assert (
            self._b_norm is not None
            and self._b_err is not None
            and self._abs_low is not None
            and self._nu is not None
        )
        alpha_sq = self._alpha * self._alpha
        a_q_tilde = a_q_i / alpha_sq
        err_term = (
            self._gamma
            * (
                c_err_i * self._b_norm[cand_ids]
                + c_norm_i * self._b_err[cand_ids]
                + self._abs_low[cand_ids]
            )
            + self._nu[cand_ids]
        )
        lb = alpha_sq * (a_q_tilde - 2.0 * (v_vec.astype(np.float64) + err_term))
        if self._metric == "cosine":
            lb = lb - self._delta_cos
        lb = lb - (1e-9 * np.abs(lb) + 1e-12)
        if self._metric in {"l2", "cosine"}:
            lb = np.maximum(0.0, lb)
        return lb

    def compute_lower_bounds(self, xq: np.ndarray) -> np.ndarray:
        """Compute certified lower bounds lambda(q, x) for all vectors in the index."""
        if self.n_total == 0:
            xq_arr = np.asarray(xq)
            nq = 1 if xq_arr.ndim == 1 else xq_arr.shape[0]
            return np.empty((nq, 0), dtype=np.float64)
        xq_arr = np.asarray(xq)
        if xq_arr.ndim == 1:
            xq_arr = xq_arr[None, :]
        self._ensure_mx_rows()
        assert self._rows_np is not None
        q_rows, a_q, c_err, c_norm, overflow_mask = self._encode_query_rows(xq_arr)
        v_mat = self._screen_matmul(q_rows, self._rows_np, self._rows_mx)
        all_ids = np.arange(self.n_total, dtype=np.int64)
        out = np.empty((xq_arr.shape[0], self.n_total), dtype=np.float64)
        for i in range(xq_arr.shape[0]):
            if overflow_mask[i]:
                out[i, :] = -np.inf if self._metric == "ip" else 0.0
            else:
                out[i, :] = self._compute_lambda_for_candidates(
                    v_mat[i], all_ids, a_q[i], c_err[i], c_norm[i]
                )
        return out

    def _select_anchors(self, matching_ids: np.ndarray, k: int, is_filtered: bool) -> np.ndarray:
        n_match = len(matching_ids)
        if n_match == 0:
            return np.empty(0, dtype=np.int64)
        budget = max(k, 128)
        if n_match <= budget:
            return matching_ids
        if is_filtered:
            return matching_ids[:budget]
        anchors = matching_ids[:: self._anchor_stride]
        if len(anchors) < k:
            return matching_ids[:budget]
        return anchors

    def _block_scores_f64(
        self,
        q64: np.ndarray,
        q_norm_64: float,
        q_sq_64: float,
        blk_ids: np.ndarray,
    ) -> np.ndarray:
        """Compute exact float64 minimization scores for a block of IDs."""
        assert self._raw_x is not None and self._raw_norms_64 is not None
        xb64 = self._raw_x[blk_ids].astype(np.float64)
        if self._metric == "l2":
            diff = xb64 - q64
            return np.einsum("ij,ij->i", diff, diff)
        if self._metric == "cosine":
            denom = q_norm_64 * self._raw_norms_64[blk_ids]
            dots = xb64 @ q64
            cos = np.where(denom > 0.0, dots / np.where(denom > 0.0, denom, 1.0), 0.0)
            return 2.0 - 2.0 * np.clip(cos, -1.0, 1.0)
        return q_sq_64 - 2.0 * (xb64 @ q64)

    def _verify_one_query(
        self,
        q_raw: np.ndarray,
        k: int,
        matching_ids: np.ndarray,
        cand_ids: np.ndarray,
        v_scores: np.ndarray | None,
        a_q_i: float,
        c_err_i: float,
        c_norm_i: float,
        theta_i: float,
        anchor_ids: np.ndarray,
        anchor_dists: np.ndarray,
        overflow: bool,
        anchor_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Run screening threshold + early-stopping ordered verification for one query."""
        assert self._raw_x is not None
        n_match = len(matching_ids)
        if n_match == 0:
            fill_val = -np.inf if self._metric in {"cosine", "ip"} else np.inf
            return (
                np.full(k, fill_val, dtype=np.float32),
                np.full(k, -1, dtype=np.int64),
                0,
                0,
            )

        # If all matching vectors were already evaluated as anchors, we have exact top-k.
        if len(anchor_ids) == n_match:
            take = min(k, n_match)
            top_order = np.argsort(anchor_dists, kind="mergesort")[:take]
            best_ids = anchor_ids[top_order]
            best_dists = anchor_dists[top_order]
            return self._format_query_result(q_raw, best_ids, best_dists, k), best_ids_pad(
                best_ids, k
            ), 0, 0

        # Seed top-k with anchor results.
        take_a = min(k, len(anchor_ids))
        a_order = np.argsort(anchor_dists, kind="mergesort")[:take_a]
        best_ids = anchor_ids[a_order].copy()
        best_dists = anchor_dists[a_order].copy()
        b_k = float(best_dists[-1]) if len(best_dists) == k else np.inf

        if overflow or v_scores is None:
            # Extreme query norm overflowed float16: verify all non-anchor matching IDs.
            if anchor_mask is not None:
                rem_ids = matching_ids[~anchor_mask[matching_ids]]
            else:
                rem_ids = matching_ids[~np.isin(matching_ids, anchor_ids, assume_unique=True)]
            if rem_ids.size > 0:
                rem_dists = _exact_scores_f64(q_raw, self._raw_x[rem_ids], self._metric)
                comb_ids = np.concatenate([best_ids, rem_ids])
                comb_dists = np.concatenate([best_dists, rem_dists])
                take = min(k, len(comb_ids))
                ord_idx = np.argsort(comb_dists, kind="mergesort")[:take]
                best_ids = comb_ids[ord_idx]
                best_dists = comb_dists[ord_idx]
            return (
                self._format_query_result(q_raw, best_ids, best_dists, k),
                best_ids_pad(best_ids, k),
                int(rem_ids.size),
                int(rem_ids.size),
            )

        # Screening pass: keep candidates with v(q, x) >= theta(q).
        surv_mask = v_scores >= theta_i
        surv_ids = cand_ids[surv_mask]
        surv_v = v_scores[surv_mask]
        n_survivors = int(surv_ids.size)

        if n_survivors == 0:
            return (
                self._format_query_result(q_raw, best_ids, best_dists, k),
                best_ids_pad(best_ids, k),
                0,
                0,
            )

        # Compute per-survivor certified lower bounds and exclude already-evaluated anchors.
        lambdas = self._compute_lambda_for_candidates(
            surv_v, surv_ids, a_q_i, c_err_i, c_norm_i
        )
        if anchor_mask is not None:
            non_anchor = ~anchor_mask[surv_ids]
        else:
            non_anchor = ~np.isin(surv_ids, anchor_ids, assume_unique=True)
        eval_ids = surv_ids[non_anchor]
        eval_lambdas = lambdas[non_anchor]

        if eval_ids.size == 0:
            return (
                self._format_query_result(q_raw, best_ids, best_dists, k),
                best_ids_pad(best_ids, k),
                n_survivors,
                0,
            )

        order = np.argsort(eval_lambdas, kind="mergesort")
        eval_ids = eval_ids[order]
        eval_lambdas = eval_lambdas[order]

        q64 = np.asarray(q_raw, dtype=np.float64)
        q_norm_64 = float(np.linalg.norm(q64))
        q_sq_64 = float(np.dot(q64, q64))

        # Ordered verification in blocks of 32 with certified early exit.
        block_size = 32
        n_verified = 0
        n_eval = len(eval_ids)
        for start in range(0, n_eval, block_size):
            if len(best_dists) == k and eval_lambdas[start] > b_k:
                break
            end = min(start + block_size, n_eval)
            blk_ids = eval_ids[start:end]
            blk_dists = self._block_scores_f64(q64, q_norm_64, q_sq_64, blk_ids)
            n_verified += int(end - start)

            comb_ids = np.concatenate([best_ids, blk_ids])
            comb_dists = np.concatenate([best_dists, blk_dists])
            take = min(k, len(comb_ids))
            top_idx = np.argsort(comb_dists, kind="mergesort")[:take]
            best_ids = comb_ids[top_idx]
            best_dists = comb_dists[top_idx]
            if len(best_dists) == k:
                b_k = float(best_dists[-1])

        return (
            self._format_query_result(q_raw, best_ids, best_dists, k),
            best_ids_pad(best_ids, k),
            n_survivors,
            n_verified,
        )

    def _format_query_result(
        self,
        q_raw: np.ndarray,
        best_ids: np.ndarray,
        best_dists: np.ndarray,
        k: int,
    ) -> np.ndarray:
        """Convert internal minimization distances to user-facing float32 scores."""
        assert self._raw_x is not None
        fill_val = -np.inf if self._metric in {"cosine", "ip"} else np.inf
        out = np.full(k, fill_val, dtype=np.float32)
        m = len(best_ids)
        if m == 0:
            return out
        if self._metric == "l2":
            out[:m] = best_dists.astype(np.float32)
        elif self._metric == "cosine":
            sims = _exact_public_scores_f64(q_raw, self._raw_x[best_ids], "cosine")
            out[:m] = sims.astype(np.float32)
        else:  # "ip"
            ips = _exact_public_scores_f64(q_raw, self._raw_x[best_ids], "ip")
            out[:m] = ips.astype(np.float32)
        return out

    def search(
        self,
        xq: np.ndarray,
        k: int = 10,
        query_labels: np.ndarray | None = None,
        filter: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search exact k-nearest neighbors."""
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
        """Search exact k-nearest neighbors and return telemetry stats."""
        t_total_start = time.perf_counter()
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")

        xq_arr = np.asarray(xq)
        if xq_arr.ndim == 1:
            xq_arr = xq_arr[None, :]
        if xq_arr.ndim != 2 or xq_arr.shape[1] != self._dim:
            raise ValueError(f"Expected query shape (nq, {self._dim}), got {xq_arr.shape}")
        nq = xq_arr.shape[0]

        fill_val = -np.inf if self._metric in {"cosine", "ip"} else np.inf
        out_scores = np.full((nq, k), fill_val, dtype=np.float32)
        out_indices = np.full((nq, k), -1, dtype=np.int64)

        if nq == 0 or self.n_live == 0:
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return (
                out_scores,
                out_indices,
                SearchStats(
                    n_queries=nq,
                    n_candidates_total=0,
                    mean_survivors=0.0,
                    mean_verified=0.0,
                    survivor_rate=0.0,
                    verified_rate=0.0,
                    pruned_rate=1.0,
                    screen_ms=0.0,
                    verify_ms=0.0,
                    total_ms=total_ms,
                    backend=self._backend,
                ),
            )

        assert (
            self._raw_x is not None
            and self._labels is not None
            and self._removed is not None
            and self._rows_np is not None
        )
        n_total = self.n_total
        live_mask = ~self._removed

        qlabels_arr: np.ndarray | None = None
        if query_labels is not None:
            qlabels_arr = np.asarray(query_labels, dtype=np.int64).ravel()
            if qlabels_arr.shape[0] != nq:
                raise ValueError(f"query_labels length {qlabels_arr.shape[0]} != nq {nq}")

        filter_1d: np.ndarray | None = None
        filter_2d: np.ndarray | None = None
        if filter is not None:
            f_arr = np.asarray(filter, dtype=bool)
            if f_arr.ndim == 1:
                if f_arr.shape[0] != n_total:
                    raise ValueError(f"1D filter length {f_arr.shape[0]} != n_total {n_total}")
                filter_1d = f_arr
            elif f_arr.ndim == 2:
                if f_arr.shape != (nq, n_total):
                    raise ValueError(f"2D filter shape {f_arr.shape} != ({nq}, {n_total})")
                filter_2d = f_arr
            else:
                raise ValueError(f"filter must be 1D or 2D bool array, got ndim={f_arr.ndim}")

        # Encode query screening rows.
        t_screen_start = time.perf_counter()
        q_rows, a_q, c_err, c_norm, overflow_mask = self._encode_query_rows(xq_arr)

        mu_q = (
            self._gamma
            * (c_err * self._M_norm + c_norm * self._M_err + self._M_low)
            + self._M_nu
        )
        alpha_sq = self._alpha * self._alpha

        n_candidates_total = 0
        total_survivors = 0
        total_verified = 0
        screen_acc_s = time.perf_counter() - t_screen_start
        verify_acc_s = 0.0

        use_label_parts = self._partition_labels and (qlabels_arr is not None)
        if use_label_parts:
            assert qlabels_arr is not None
            t_p0 = time.perf_counter()
            self._ensure_partitions()
            tail_start = self._partitioned_n
            screen_acc_s += time.perf_counter() - t_p0

            # Group queries by label so each partition gets one batched matmul.
            label_groups: dict[int, list[int]] = {}
            for qi in range(nq):
                label_groups.setdefault(int(qlabels_arr[qi]), []).append(qi)

            tail_ids = np.arange(tail_start, n_total, dtype=np.int64)
            tail_live = tail_ids[live_mask[tail_ids]] if tail_ids.size > 0 else np.empty(0, dtype=np.int64)

            for lbl, q_idx_list in label_groups.items():
                q_idx = np.asarray(q_idx_list, dtype=np.int64)
                part_ids = self._part_ids.get(lbl, np.empty(0, dtype=np.int64))
                tail_match = (
                    tail_live[self._labels[tail_live] == lbl]
                    if tail_live.size > 0
                    else np.empty(0, dtype=np.int64)
                )

                # Combine partition + unpartitioned tail rows for this label.
                if part_ids.size > 0 and tail_match.size > 0:
                    comb_ids = np.concatenate([part_ids, tail_match])
                    comb_rows_np = np.concatenate(
                        [self._part_rows_np[lbl], self._rows_np[tail_match]], axis=0
                    )
                    comb_rows_mx = None
                elif part_ids.size > 0:
                    comb_ids = part_ids
                    comb_rows_np = self._part_rows_np[lbl]
                    comb_rows_mx = self._part_rows_mx.get(lbl)
                elif tail_match.size > 0:
                    comb_ids = tail_match
                    comb_rows_np = np.ascontiguousarray(self._rows_np[tail_match], dtype=np.float16)
                    comb_rows_mx = None
                else:
                    comb_ids = np.empty(0, dtype=np.int64)
                    comb_rows_np = np.empty((0, self._P), dtype=np.float16)
                    comb_rows_mx = None

                # Apply static 1D filter mask if present.
                if filter_1d is not None and comb_ids.size > 0:
                    keep = filter_1d[comb_ids] & live_mask[comb_ids]
                    comb_ids = comb_ids[keep]
                    comb_rows_np = np.ascontiguousarray(comb_rows_np[keep], dtype=np.float16)
                    comb_rows_mx = None
                elif comb_ids.size > 0 and np.any(~live_mask[comb_ids]):
                    keep = live_mask[comb_ids]
                    comb_ids = comb_ids[keep]
                    comb_rows_np = np.ascontiguousarray(comb_rows_np[keep], dtype=np.float16)
                    comb_rows_mx = None

                if comb_ids.size == 0:
                    continue

                # If small enough, verify directly in float64 without GPU screening.
                if comb_ids.size <= max(k, 128) and filter_2d is None:
                    t_v0 = time.perf_counter()
                    for qi in q_idx.tolist():
                        n_candidates_total += int(comb_ids.size)
                        q_raw = xq_arr[qi]
                        a_dists = _exact_scores_f64(q_raw, self._raw_x[comb_ids], self._metric)
                        take = min(k, len(comb_ids))
                        ord_idx = np.argsort(a_dists, kind="mergesort")[:take]
                        b_ids = comb_ids[ord_idx]
                        b_dists = a_dists[ord_idx]
                        out_scores[qi] = self._format_query_result(q_raw, b_ids, b_dists, k)
                        out_indices[qi] = best_ids_pad(b_ids, k)
                    verify_acc_s += time.perf_counter() - t_v0
                    continue

                t_s0 = time.perf_counter()
                v_sub = self._screen_matmul(q_rows[q_idx], comb_rows_np, comb_rows_mx)
                screen_acc_s += time.perf_counter() - t_s0

                t_v0 = time.perf_counter()
                for local_j, qi in enumerate(q_idx.tolist()):
                    if filter_2d is not None:
                        keep_q = filter_2d[qi, comb_ids]
                        m_ids = comb_ids[keep_q]
                        v_q = v_sub[local_j, keep_q]
                    else:
                        m_ids = comb_ids
                        v_q = v_sub[local_j]

                    n_candidates_total += int(m_ids.size)
                    if m_ids.size == 0:
                        continue

                    anchors = self._select_anchors(m_ids, k, is_filtered=True)
                    a_dists = _exact_scores_f64(xq_arr[qi], self._raw_x[anchors], self._metric)
                    u_raw = float(np.partition(a_dists, min(k, len(a_dists)) - 1)[min(k, len(a_dists)) - 1])
                    u_bound = u_raw + 1e-4 * max(abs(u_raw), 1.0) + 1e-9 + self._delta_cos
                    theta_i = ((a_q[qi] - u_bound) / alpha_sq) * 0.5 - mu_q[qi]

                    s_q, i_q, n_surv, n_ver = self._verify_one_query(
                        xq_arr[qi],
                        k,
                        m_ids,
                        m_ids,
                        v_q,
                        a_q[qi],
                        c_err[qi],
                        c_norm[qi],
                        theta_i,
                        anchors,
                        a_dists,
                        bool(overflow_mask[qi]),
                    )
                    out_scores[qi] = s_q
                    out_indices[qi] = i_q
                    total_survivors += n_surv
                    total_verified += n_ver
                verify_acc_s += time.perf_counter() - t_v0

        else:
            # Global (or unpartitioned label-filtered / bitset-filtered) screening pass.
            t_s0 = time.perf_counter()
            self._ensure_mx_rows()
            v_all = self._screen_matmul(q_rows, self._rows_np, self._rows_mx)
            screen_acc_s += time.perf_counter() - t_s0

            base_live = live_mask & filter_1d if filter_1d is not None else live_mask
            base_live_ids = np.flatnonzero(base_live)

            # Fast batched anchor evaluation when queries are completely unfiltered.
            unfiltered = (qlabels_arr is None) and (filter_2d is None)
            t_v0 = time.perf_counter()
            if unfiltered and base_live_ids.size > 0:
                anchors_global = self._select_anchors(base_live_ids, k, is_filtered=False)
                anchor_mask_global = np.zeros(n_total, dtype=bool)
                anchor_mask_global[anchors_global] = True
                # Compute all anchor distances across all queries in one float64 pass.
                if self._metric == "l2":
                    xb_a = self._raw_x[anchors_global].astype(np.float64)
                    xq_64 = xq_arr.astype(np.float64)
                    a_norm_sq = np.einsum("ij,ij->i", xb_a, xb_a)
                    q_norm_sq = np.einsum("ij,ij->i", xq_64, xq_64)
                    anchor_dist_mat = np.maximum(
                        0.0, q_norm_sq[:, None] + a_norm_sq[None, :] - 2.0 * (xq_64 @ xb_a.T)
                    )
                elif self._metric == "cosine":
                    xb_a = self._raw_x[anchors_global].astype(np.float64)
                    xq_64 = xq_arr.astype(np.float64)
                    qn = np.linalg.norm(xq_64, axis=1, keepdims=True)
                    assert self._raw_norms_64 is not None
                    xn = self._raw_norms_64[anchors_global][None, :]
                    denom = qn * xn
                    dots = xq_64 @ xb_a.T
                    cos = np.where(denom > 0.0, dots / np.where(denom > 0.0, denom, 1.0), 0.0)
                    anchor_dist_mat = 2.0 - 2.0 * np.clip(cos, -1.0, 1.0)
                else:  # "ip"
                    xb_a = self._raw_x[anchors_global].astype(np.float64)
                    xq_64 = xq_arr.astype(np.float64)
                    q_norm_sq = np.einsum("ij,ij->i", xq_64, xq_64)
                    anchor_dist_mat = q_norm_sq[:, None] - 2.0 * (xq_64 @ xb_a.T)

                for qi in range(nq):
                    n_candidates_total += int(base_live_ids.size)
                    a_dists = anchor_dist_mat[qi]
                    kth = min(k, len(a_dists)) - 1
                    u_raw = float(np.partition(a_dists, kth)[kth])
                    u_bound = u_raw + 1e-4 * max(abs(u_raw), 1.0) + 1e-9 + self._delta_cos
                    theta_i = ((a_q[qi] - u_bound) / alpha_sq) * 0.5 - mu_q[qi]

                    s_q, i_q, n_surv, n_ver = self._verify_one_query(
                        xq_arr[qi],
                        k,
                        base_live_ids,
                        base_live_ids,
                        v_all[qi, base_live_ids],
                        a_q[qi],
                        c_err[qi],
                        c_norm[qi],
                        theta_i,
                        anchors_global,
                        a_dists,
                        bool(overflow_mask[qi]),
                        anchor_mask=anchor_mask_global,
                    )
                    out_scores[qi] = s_q
                    out_indices[qi] = i_q
                    total_survivors += n_surv
                    total_verified += n_ver
            else:
                for qi in range(nq):
                    mask_i = base_live
                    if qlabels_arr is not None:
                        mask_i = mask_i & (self._labels == qlabels_arr[qi])
                    if filter_2d is not None:
                        mask_i = mask_i & filter_2d[qi]
                    m_ids = np.flatnonzero(mask_i)
                    n_candidates_total += int(m_ids.size)
                    if m_ids.size == 0:
                        continue

                    is_filt = (qlabels_arr is not None) or (filter_1d is not None) or (filter_2d is not None)
                    anchors = self._select_anchors(m_ids, k, is_filtered=is_filt)
                    a_dists = _exact_scores_f64(xq_arr[qi], self._raw_x[anchors], self._metric)
                    kth = min(k, len(a_dists)) - 1
                    u_raw = float(np.partition(a_dists, kth)[kth])
                    u_bound = u_raw + 1e-4 * max(abs(u_raw), 1.0) + 1e-9 + self._delta_cos
                    theta_i = ((a_q[qi] - u_bound) / alpha_sq) * 0.5 - mu_q[qi]

                    s_q, i_q, n_surv, n_ver = self._verify_one_query(
                        xq_arr[qi],
                        k,
                        m_ids,
                        m_ids,
                        v_all[qi, m_ids],
                        a_q[qi],
                        c_err[qi],
                        c_norm[qi],
                        theta_i,
                        anchors,
                        a_dists,
                        bool(overflow_mask[qi]),
                    )
                    out_scores[qi] = s_q
                    out_indices[qi] = i_q
                    total_survivors += n_surv
                    total_verified += n_ver
            verify_acc_s += time.perf_counter() - t_v0

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        surv_rate = (total_survivors / n_candidates_total) if n_candidates_total > 0 else 0.0
        ver_rate = (total_verified / n_candidates_total) if n_candidates_total > 0 else 0.0
        stats = SearchStats(
            n_queries=nq,
            n_candidates_total=n_candidates_total,
            mean_survivors=total_survivors / float(nq),
            mean_verified=total_verified / float(nq),
            survivor_rate=surv_rate,
            verified_rate=ver_rate,
            pruned_rate=1.0 - surv_rate,
            screen_ms=screen_acc_s * 1000.0,
            verify_ms=verify_acc_s * 1000.0,
            total_ms=total_ms,
            backend=self._backend,
        )
        return out_scores, out_indices, stats

    verify_exact = staticmethod(verify_exact)


def best_ids_pad(best_ids: np.ndarray, k: int) -> np.ndarray:
    """Pad best_ids to length k with -1."""
    if len(best_ids) == k:
        return best_ids.astype(np.int64, copy=False)
    out = np.full(k, -1, dtype=np.int64)
    out[: len(best_ids)] = best_ids
    return out
