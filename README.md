<p align="center">
  <img src="assets/banner.jpg" alt="zarc-code — Exact Certified-Exclusion Retrieval Benchmarks for Coding Agents" width="100%" />
</p>

# zarc-code

Companion benchmark repository for the `amund.blog` post **"Do Coding Agents Still Need Approximate Search? Exact Retrieval (Zarc) for Agentic Harnesses"** ([Part 2](https://amund.blog/exact-retrieval-zarc-coding-agents/)).

> **4-Part Zarc Exact-Retrieval Series on `amund.blog`:**
> - **Series Hub:** [Exact Retrieval Across Docs, Code, and Math](https://amund.blog/exact-retrieval-across-docs-code-math/)
> - **Part 1 (Modern RAG):** [Exact Retrieval (Zarc) for Modern RAG](https://amund.blog/exact-retrieval-zarc-modern-rag/) · [atveit/zarc-rag](https://github.com/atveit/zarc-rag)
> - **Part 2 (Coding Agents):** [Exact Retrieval (Zarc) for Coding Agents](https://amund.blog/exact-retrieval-zarc-coding-agents/) · **this repo (`atveit/zarc-code`)**
> - **Part 3 (Formal Math):** [Exact Retrieval (Zarc) for Lean 4 Formal Math](https://amund.blog/exact-retrieval-zarc-lean4-formal-math/) · [atveit/zarc-lean](https://github.com/atveit/zarc-lean)

---

## What's Inside

- **Exact Zarc Certified Exclusion ([`zarc_code/certified_exclusion.py`](zarc_code/certified_exclusion.py))**
  - Implements Zarc ([arXiv:2611.29252](https://arxiv.org/abs/2611.29252), Dongfang Zhao — Appendices A, B, F, K & `hpdic/libcertex`) via `CertifiedExclusionIndex` (plus `SearchStats` and tie-aware `verify_exact`).
  - **Apple Silicon MLX unified-memory GPU screening + zero-copy CPU `float64` ordered verification:** projects vectors onto an orthonormal PCA basis (`width="auto"` selects `min(dim, 128)` for `dim >= 256`, `min(dim, 64)` otherwise) into padded `float16` screening rows, casts to `float32` for strict FP32-accumulated Metal `mx.matmul` (with NumPy fallback), applies anchor upper bounds and `float16` tombstones (`remove()`), and runs block-32 CPU `float64` verification with certified early stopping.
  - Supports `"cosine"`, `"l2"`, and `"ip"` metrics, label partitioning (`partition_labels=True`), `query_labels`, 1D/2D boolean `filter` masks, and live `add`/`remove`.

- **Drop-in Linux CUDA 12.9 `libcertex` Backend ([`zarc_code/certex_backend.py`](zarc_code/certex_backend.py))**
  - `CertexCodeIndex` wraps `certex.Index` (`hpdic/libcertex`) with the exact same `add`/`remove`/`search`/`search_with_stats` interface, external-key to sequential internal `int64` ID mapping, and cosine unit-normalization.
  - Requires Linux x86-64, CUDA 12.9, and an NVIDIA GPU (`SM >= 8.0`):
    ```bash
    pip install torch --index-url https://download.pytorch.org/whl/cu129
    pip install certex
    ```

- **Fair In-Traversal Filtered HNSW & Exact Flat Baselines ([`zarc_code/baselines.py`](zarc_code/baselines.py))**
  - `FaissFilteredHNSWIndex`: `faiss.IndexHNSWFlat` (`METRIC_INNER_PRODUCT`) using in-traversal `faiss.SearchParametersHNSW` + `faiss.IDSelectorBitmap` for label constraints, arbitrary ID filters, and tombstones.
  - `HnswlibFilteredIndex`: `hnswlib.Index(space="cosine")` using true in-traversal `filter=` Python functors (`knn_query(..., filter=pred)`) with binary-search fallback and dead-end telemetry (`n_dead_ends`, `n_short_results`).
  - `ExactFlatIndex`: exhaustive exact cosine similarity baseline (`dtype="float64"` or `"float32"`, `backend="numpy"` or `"mlx"`).

- **Real Coding-Agent Datasets & AST Churn Engine ([`zarc_code/ast_churn.py`](zarc_code/ast_churn.py), [`zarc_code/metrics.py`](zarc_code/metrics.py))**
  - `claudios/code_search_net`: 45,283 AST-docstring-stripped Python functions across 1,359 real GitHub repositories.
  - `CoIR-Retrieval/cosqa`: 20,604 Python snippets + 500 developer queries.
  - Real `pallets/flask` `git log` Tree-sitter AST commit churn from `SWE-bench_Verified`, replayed with `extract_python_chunks` / `extract_repo_chunks` and scored with `recall_at_k`, `rank_band_recall`, and `gold_retrieval_metrics` (`Recall@k`, `MRR@10`, `NDCG@10`).

---

## Quickstart

Reproduce the full test suite and all five benchmark experiments (`01` → `05`) in three commands:

```bash
# 1. Create virtualenv and install zarc-code (use `.[dev]` instead of `.[mlx,dev]` on Linux/CPU)
uv venv && uv pip install -e ".[mlx,dev]"

# 2. Verify exactness, AST churn, and baseline unit tests
.venv/bin/pytest

# 3. Run all five benchmark scripts (01 -> 05) and generate results/ figures
for s in benchmarks/0[1-5]_*.py; do .venv/bin/python "$s"; done
```

On Linux x86-64 with CUDA 12.9 (`SM >= 8.0`), install the `certex` backend after step 1:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu129
pip install certex
```

---

## Benchmark Summary

All measurements below were collected on **Apple M2 Max** (`arm64`, Python 3.12.9, MLX GPU + CPU `float64` verification) using `BAAI/bge-small-en-v1.5` (384-dim) embeddings. Exact ground truth is computed in `float64`.

![Empirical Contrast: HNSW vs. Zarc on Real Code](assets/empirical_contrast.jpg)

### 1. Filtered Real GitHub Repo Cliff (`claudios/code_search_net`)

Evaluated across **45,283 docstring-stripped Python functions** spanning **1,359 real GitHub repositories** (98.76% AST-stripped, 500 queries). Filtering by `real_github_repo` yields a mean selectivity of **0.074%** (0.000736).

| Filter Regime | Index | Recall@10 | Recall@50 | Exact Top-10 | Rank 26–50 | 5-Hop Chain | Dead-Ends@10 | Batch QPS (`k=10`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Unfiltered (100%) | `zarc_mlx` | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0** | 188 |
| Unfiltered (100%) | `exact_flat_mlx` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 3,278 |
| Unfiltered (100%) | `faiss_hnsw_ef64` | 98.8% | 94.6% | 91.0% | 91.9% | 74.2% | 0 | 26,863 |
| Unfiltered (100%) | `hnswlib_ef64` | 98.5% | 94.3% | 90.0% | 91.5% | 67.9% | 0 | 1,796 |
| 10% Selectivity | `zarc_mlx` | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0** | 649 |
| 10% Selectivity | `faiss_hnsw_ef64` | 94.2% | 74.6% | 68.0% | 62.8% | 31.1% | 0 | 9,624 |
| 1% Selectivity | `zarc_mlx` | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0** | **1,929** |
| 1% Selectivity | `faiss_hnsw_ef64` | 85.6% | 54.9% | 49.6% | 39.2% | 14.4% | 14 | 1,622 |
| 1% Selectivity | `hnswlib_ef64` | 100.0% | 99.9% | 100.0% | 99.8% | 100.0% | 0 | 77 |
| Real Repo (0.074%) | `zarc_mlx` | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0** | **3,082** |
| Real Repo (0.074%) | `exact_flat_mlx` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 290 |
| Real Repo (0.074%) | `faiss_hnsw_ef64` | 82.4% | 51.7% | 48.4% | 37.5% | 13.3% | 80 | 941 |
| Real Repo (0.074%) | `faiss_hnsw_ef128` | 87.6% | 60.7% | 57.8% | 47.8% | 19.4% | 49 | 893 |
| Real Repo (0.074%) | `hnswlib_ef64` | 100.0% | 99.9% | 100.0% | 99.8% | 100.0% | 0 | 38 |

![Filtered Recall Cliff](results/fig_filtered_recall_cliff.png)

### 2. Borderline Rank Survival (`CoIR-Retrieval/cosqa` & `code_search_net`)

Exactness matters most for **borderline gold candidates** (true ground-truth ranks `11–50` that an agentic reranker or multi-hop planner inspects). On CoSQA (`20,604` snippets, `500` queries), Zarc achieves **100.0% tie-aware exact recall** (`Recall@10` and `Recall@50`); under `1%` k-means bucket filtering (`sel_1pct_kmeans100`), Faiss HNSW drops to **65.0%** in rank band `26–50` and **88.1%** borderline survival (`96/109`), while on CSN `real_github_repo` Faiss `ef=64` drops to **37.5%** in rank band `26–50` and **62.5%** borderline survival (`10/16`).

| Dataset & Regime | Index | Rank 1–10 | Rank 11–25 | Rank 26–50 | Borderline Survival (11–50) | Dead-Ends@10 |
|---|---|---:|---:|---:|---:|---:|
| CoSQA Unfiltered | `zarc_mlx` | **100.0%** | **100.0%** | **95.5%** | 97.8% (`133/136`) | **0** |
| CoSQA Unfiltered | `faiss_hnsw_ef64` | 98.5% | 96.4% | 91.1% | 98.5% (`134/136`) | 0 |
| CoSQA Unfiltered | `hnswlib_ef64` | 98.7% | 96.9% | 91.2% | 97.1% (`132/136`) | 0 |
| CoSQA 1% Filtered | `zarc_mlx` | **100.0%** | **100.0%** | **95.8%** | **100.0%** (`109/109`) | **0** |
| CoSQA 1% Filtered | `faiss_hnsw_ef64` | 93.0% | 81.9% | 65.0% | 88.1% (`96/109`) | 13 |
| CoSQA 1% Filtered | `hnswlib_ef64` | 99.9% | 99.9% | 95.8% | 100.0% (`109/109`) | 0 |
| CSN Real Repo (0.074%) | `zarc_mlx` | **100.0%** | **100.0%** | **100.0%** | **100.0%** (`16/16`) | **0** |
| CSN Real Repo (0.074%) | `faiss_hnsw_ef64` | 82.4% | 55.4% | 37.5% | 62.5% (`10/16`) | 80 |
| CSN Real Repo (0.074%) | `faiss_hnsw_ef128` | 87.6% | 65.2% | 47.8% | 68.8% (`11/16`) | 49 |

![Borderline Rank Survival](results/fig_borderline_rank_survival.png)

### 3. Real `git log` AST Churn Drift (`pallets/flask` & 50% Monorepo Churn)

- **Part A (`pallets/flask` AST Replay):** Replays **223 real `git` commits** (`2,323` chunk deletions, `2,394` additions) starting from `831` Flask AST chunks + `15,000` background vectors (`150` queries).
- **Part B (50% Monorepo Churn):** Simulates **1,000 commits** (`10` edits/commit = `50%` turnover) over `20,000` live vectors across `100` buckets (`1%` selectivity, `200` queries).

| Experiment | Index | R@10 (Start → End) | Exact Top-10 (Start → End) | Dead-Ends (Start → End) | Query Time End (`ms/100q`) | Cum. Update Time |
|---|---|---:|---:|---:|---:|---:|
| `pallets/flask` (223 commits) | `zarc_mlx` | **100.0% → 100.0%** | **100.0% → 100.0%** | **0 → 0** | 52.5 ms | 2.16 s |
| `pallets/flask` (223 commits) | `faiss_hnsw_ef64` | 99.5% → 95.7% | 96.0% → 79.3% | 0 → 2 | 2.1 ms | 0.74 s |
| `pallets/flask` (223 commits) | `hnswlib_tombstone` | 99.9% → 100.0% | 99.3% → 100.0% | 0 → 0 | 102.6 ms | 4.02 s |
| `pallets/flask` (223 commits) | `hnswlib_replace` | 99.9% → 99.9% | 99.3% → 98.7% | 0 → 0 | 63.9 ms | 21.90 s |
| Monorepo 50% Churn (1% sel) | `zarc_mlx` | **100.0% → 100.0%** | **100.0% → 100.0%** | **0 → 0** | **58.4 ms** | 12.25 s |
| Monorepo 50% Churn (1% sel) | `faiss_hnsw_ef64` | 44.8% → 34.4% | 2.5% → 0.5% | 99 → 143 | 127.1 ms | 6.43 s |
| Monorepo 50% Churn (1% sel) | `hnswlib_tombstone` | 100.0% → 100.0% | 100.0% → 100.0% | 0 → 0 | 2,058.2 ms | 23.26 s |
| Monorepo 50% Churn (1% sel) | `hnswlib_replace` | 100.0% → 100.0% | 100.0% → 100.0% | 0 → 0 | 1,365.3 ms | 136.85 s |

![Git Churn Drift](results/fig_git_churn_drift.png)

### 4. Certified Exclusion Pruning & Apple M2 Max MLX Scaling

- **Part A (Code Manifold vs. Uniform Random, `k=10`, 200 queries):** Real code embeddings exhibit sharp PCA spectral decay, enabling Zarc to prune **98.1%** of candidates at `m=256` on CSN (`64.3` vectors verified in `float64`, `100.0%` exact recall) and **97.4%** on CoSQA (`56.6` verified), versus **0.02%** pruned on isotropic uniform random vectors.

| Projection Width (`m`) | CSN (`45k`) Pruned | CSN Verified (`k=10`) | CSN Total Time | CoSQA (`20k`) Pruned | Uniform (`45k`) Pruned | Exact `float64` Recall |
|---:|---:|---:|---:|---:|---:|---:|
| `32` | 2.2% | 34,740 (76.7%) | 9,728.7 ms | 7.7% | 0.00% | **100.0%** |
| `64` | 19.4% | 17,426 (38.5%) | 4,245.8 ms | 32.1% | 0.00% | **100.0%** |
| `128` | 69.7% | 2,218 (4.9%) | 931.1 ms | 75.6% | 0.00% | **100.0%** |
| `192` | 92.5% | 277 (0.61%) | 252.1 ms | 92.5% | 0.00% | **100.0%** |
| `256` | **98.1%** | **64.3 (0.14%)** | **250.2 ms** | **97.4%** | 0.02% | **100.0%** |

- **Part B (M2 Max MLX Unified-Memory Scaling, `width=128`, `nq=128` queries, `dim=384`):**

| Corpus `N` | Zarc MLX Screen | Zarc NumPy Screen | MLX Speedup | Exact Flat MLX | Exact Flat NumPy | FP16 Screen Rows | FP32 Raw Vectors |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `10,000` | **1.44 ms** | 6.50 ms | 4.5x | 2.80 ms | 20.63 ms | 3.66 MB | 14.65 MB |
| `20,000` | **2.09 ms** | 4.15 ms | 2.0x | 5.28 ms | 38.64 ms | 7.32 MB | 29.30 MB |
| `45,283` | **2.07 ms** | 8.44 ms | 4.1x | 5.63 ms | 83.38 ms | 16.58 MB | 66.33 MB |
| `100,000` | **3.27 ms** | 17.99 ms | 5.5x | 9.33 ms | 191.23 ms | 36.62 MB | 146.48 MB |
| `200,000` | **5.57 ms** | 47.82 ms | **8.6x** | 19.39 ms | 391.43 ms | **73.24 MB** (`0.25x`) | 292.97 MB |

![Certified Exclusion Pruning](results/fig_certified_exclusion_pruning.png)

---

## Hardware & Scale Notes

- **When `<500k` Flat brute force suffices vs. `1M–1B` Zarc GPU+Host scale:**
  - Below ~500k functions/chunks (e.g., a single repository or small multi-repo coding-agent workspace), exhaustive `ExactFlatIndex` (`float32` on Apple Silicon MLX or CPU BLAS) already runs in milliseconds. At this scale, Zarc's primary advantage over HNSW is eliminating graph build/mutation overhead and filtered traversal dead-ends while guaranteeing exact `float64` results—raw query latency can be comparable to or slightly slower than a single flat matmul because screening + anchor evaluation has fixed overhead.
  - At `1M–1B` scale (org-wide monorepos, large multi-repo indices, or cross-session agent memory that outgrows GPU VRAM), holding full `float32`/`float64` vectors on GPU is memory-prohibitive. Zarc keeps compact `float16` PCA screening rows on the GPU (`width + 5` padded columns) while keeping full-precision vectors in host memory (or Apple Silicon unified memory), pruning the vast majority of non-matching candidates before CPU `float64` ordered verification with **zero graph rebuilds** under continuous `git` churn and **100% exact Recall@k**.

- **Apple Silicon MLX FP16-accumulation precision note:**
  - On Apple Silicon Metal/MLX, `float16 @ float16` matmul can accumulate internally in `float16`, which violates Zarc's strict `float32` accumulation bound (`gamma = 16 * P * 2^-24` in `CertifiedExclusionIndex`).
  - To preserve mathematically certified exclusion bounds, `CertifiedExclusionIndex._screen_matmul` explicitly casts the `float16` screening rows to `float32` prior to `mx.matmul(q_mx, db_mx.T)` so Metal accumulates strictly in `float32`, while unified memory avoids PCIe copies during CPU `float64` verification. On Linux CUDA with `libcertex` (`CertexCodeIndex`), NVIDIA Tensor Cores natively support `FP16 -> FP32` mixed-precision accumulation without this cast.

---

## License

MIT — see [LICENSE](LICENSE).
