<p align="center">
  <img src="assets/banner.jpg" alt="zarc-code — Exact Certified-Exclusion Retrieval Benchmarks for Coding Agents" width="100%" />
</p>

# zarc-code

Companion benchmark repository for the `amund.blog` post **"Do Coding Agents Still Need Approximate Search? Exact Retrieval (Zarc) for Agentic Harnesses"**.

> **Sibling RAG companion:** [atveit/zarc-rag](https://github.com/atveit/zarc-rag) · [Exact Retrieval (Zarc) for Modern RAG](https://amund.blog/exact-retrieval-zarc-modern-rag/)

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

<!-- RESULTS_TABLE_TBD -->

### 1. Filtered Recall Cliff (`claudios/code_search_net`)
![Filtered Recall Cliff](results/fig_filtered_recall_cliff.png)

### 2. Borderline Rank Survival (`CoIR-Retrieval/cosqa`)
![Borderline Rank Survival](results/fig_borderline_rank_survival.png)

### 3. Real `git log` AST Churn Drift (`pallets/flask` from `SWE-bench_Verified`)
![Git Churn Drift](results/fig_git_churn_drift.png)

### 4. Certified Exclusion Pruning & Latency Breakdown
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
