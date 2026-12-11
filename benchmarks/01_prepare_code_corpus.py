"""Prepare real-world Python code retrieval corpora and SWE-bench metadata.

Outputs:
1. data_cache/csn_python_45k.npz
   - CodeSearchNet Python (test + validation = 45,283 functions, 1,359 repos)
   - Leading AST docstrings stripped from corpus code bodies
   - 1,000 reproducible (seed=42) queries from test repos with >= 25 functions
   - BAAI/bge-small-en-v1.5 normalized embeddings (float32, dim=384)
2. data_cache/cosqa_20k.npz
   - CoIR-Retrieval/cosqa (20,604 corpus snippets + 500 test queries)
   - BAAI/bge-small-en-v1.5 normalized embeddings (float32, dim=384)
3. data_cache/flask_repo
   - Shallow clone (--depth 600) of https://github.com/pallets/flask.git
4. results/dataset_summary.json
   - Exact counts, timings, docstring-strip rate, repo-size distribution, and
     princeton-nlp/SWE-bench_Verified summary statistics.
"""

from __future__ import annotations

import ast
from collections import Counter
import json
from pathlib import Path
import subprocess
import textwrap
import time
import warnings

from datasets import load_dataset
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE = ROOT / "data_cache"
RESULTS_DIR = ROOT / "results"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CSN_SEED = 42
CSN_NUM_QUERIES = 1000
CSN_MIN_REPO_SIZE = 25
BATCH_SIZE = 256


def strip_leading_docstring(code: str) -> tuple[str, bool, bool]:
    """Strip a leading AST docstring from a Python function/class string.

    Returns (processed_code, was_stripped, had_syntax_error).
    """
    dedented = textwrap.dedent(code)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(dedented)
    except SyntaxError:
        return code, False, True

    stripped = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
                stripped = True
            break

    if not stripped:
        return code, False, False

    try:
        return ast.unparse(tree), True, False
    except Exception:
        return code, False, True


def encode_texts(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Embed texts and return L2-normalized float32 embeddings."""
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    emb = np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)
    if not np.all(np.isfinite(emb)):
        raise ValueError("Non-finite values encountered in embeddings")
    return emb


def compute_recall_at_k(
    corpus_emb: np.ndarray,
    query_emb: np.ndarray,
    gold_idx: np.ndarray,
    k: int = 10,
) -> float:
    """Sanity-check retrieval Recall@k on normalized embeddings."""
    scores = query_emb @ corpus_emb.T
    topk = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    hits = np.any(topk == gold_idx[:, None], axis=1)
    return float(np.mean(hits))


def prepare_csn(model: SentenceTransformer) -> dict:
    """Load, docstring-strip, sample queries, embed, and save CSN Python 45k."""
    t0 = time.perf_counter()
    ds_test = load_dataset("claudios/code_search_net", "python", split="test")
    ds_val = load_dataset("claudios/code_search_net", "python", split="validation")

    test_repos = list(ds_test["repository_name"])
    val_repos = list(ds_val["repository_name"])
    all_repos = test_repos + val_repos

    test_codes = list(ds_test["func_code_string"])
    val_codes = list(ds_val["func_code_string"])
    all_codes = test_codes + val_codes

    test_docs = list(ds_test["func_documentation_string"])

    n_test = len(ds_test)
    n_val = len(ds_val)
    n_total = len(all_codes)

    t_strip_start = time.perf_counter()
    stripped_codes: list[str] = []
    n_stripped = 0
    n_syntax_err = 0
    for code in all_codes:
        cleaned, was_stripped, had_err = strip_leading_docstring(code)
        stripped_codes.append(cleaned)
        n_stripped += int(was_stripped)
        n_syntax_err += int(had_err)
    t_strip = time.perf_counter() - t_strip_start

    unique_repos = sorted(set(all_repos))
    repo_to_id = {name: idx for idx, name in enumerate(unique_repos)}
    real_repo_ids = np.array(
        [repo_to_id[name] for name in all_repos], dtype=np.int32
    )
    repo_names = np.array(unique_repos)

    repo_counts = Counter(all_repos)
    counts_arr = np.array([repo_counts[r] for r in unique_repos], dtype=np.int64)
    ge25_counts = counts_arr[counts_arr >= CSN_MIN_REPO_SIZE]

    eligible_test_indices = np.array(
        [
            idx
            for idx in range(n_test)
            if repo_counts[test_repos[idx]] >= CSN_MIN_REPO_SIZE
            and bool((test_docs[idx] or "").strip())
        ],
        dtype=np.int64,
    )
    if len(eligible_test_indices) < CSN_NUM_QUERIES:
        raise RuntimeError(
            f"Only {len(eligible_test_indices)} eligible test queries, "
            f"need {CSN_NUM_QUERIES}"
        )

    rng = np.random.default_rng(CSN_SEED)
    sampled_idx = np.sort(
        rng.choice(eligible_test_indices, size=CSN_NUM_QUERIES, replace=False)
    ).astype(np.int64)
    query_texts = [test_docs[int(i)] for i in sampled_idx]
    query_gold_idx = sampled_idx
    query_real_repo_id = real_repo_ids[query_gold_idx].astype(np.int32)

    t_embed_start = time.perf_counter()
    corpus_emb = encode_texts(model, stripped_codes, batch_size=BATCH_SIZE)
    query_emb = encode_texts(model, query_texts, batch_size=BATCH_SIZE)
    t_embed = time.perf_counter() - t_embed_start

    out_path = DATA_CACHE / "csn_python_45k.npz"
    np.savez(
        out_path,
        corpus_emb=corpus_emb,
        real_repo_ids=real_repo_ids,
        repo_names=repo_names,
        query_emb=query_emb,
        query_gold_idx=query_gold_idx,
        query_real_repo_id=query_real_repo_id,
    )

    unfiltered_r10 = compute_recall_at_k(corpus_emb, query_emb, query_gold_idx, k=10)
    t_total = time.perf_counter() - t0

    return {
        "npz_path": str(out_path),
        "n_corpus": n_total,
        "n_test": n_test,
        "n_validation": n_val,
        "n_repos": len(unique_repos),
        "n_queries": CSN_NUM_QUERIES,
        "seed": CSN_SEED,
        "min_repo_size_for_queries": CSN_MIN_REPO_SIZE,
        "eligible_test_queries": int(len(eligible_test_indices)),
        "n_docstrings_stripped": n_stripped,
        "docstring_strip_rate": round(n_stripped / n_total, 6),
        "n_ast_syntax_errors": n_syntax_err,
        "n_without_leading_docstring": n_total - n_stripped - n_syntax_err,
        "repo_size_distribution": {
            "min": int(counts_arr.min()),
            "p25": float(np.percentile(counts_arr, 25)),
            "median": float(np.median(counts_arr)),
            "mean": float(np.mean(counts_arr)),
            "p75": float(np.percentile(counts_arr, 75)),
            "p95": float(np.percentile(counts_arr, 95)),
            "max": int(counts_arr.max()),
            "n_repos_ge_25": int(len(ge25_counts)),
            "ge_25_selectivity_min": float(ge25_counts.min() / n_total),
            "ge_25_selectivity_median": float(np.median(ge25_counts) / n_total),
            "ge_25_selectivity_max": float(ge25_counts.max() / n_total),
        },
        "shapes": {
            "corpus_emb": list(corpus_emb.shape),
            "real_repo_ids": list(real_repo_ids.shape),
            "repo_names": list(repo_names.shape),
            "query_emb": list(query_emb.shape),
            "query_gold_idx": list(query_gold_idx.shape),
            "query_real_repo_id": list(query_real_repo_id.shape),
        },
        "unfiltered_recall_at_10_sanity": round(unfiltered_r10, 4),
        "timings_sec": {
            "ast_strip": round(t_strip, 3),
            "embed": round(t_embed, 3),
            "total": round(t_total, 3),
        },
    }


def prepare_cosqa(model: SentenceTransformer) -> dict:
    """Load, embed, and save CoIR-Retrieval/cosqa (20,604 corpus + 500 test)."""
    t0 = time.perf_counter()
    ds_corpus = load_dataset("CoIR-Retrieval/cosqa", "corpus", split="corpus")
    ds_queries = load_dataset("CoIR-Retrieval/cosqa", "queries", split="queries")
    ds_qrels = load_dataset("CoIR-Retrieval/cosqa", "default", split="test")

    corpus_ids = list(ds_corpus["_id"])
    corpus_texts = list(ds_corpus["text"])
    corpus_id_to_idx = {cid: idx for idx, cid in enumerate(corpus_ids)}

    query_id_to_text = dict(zip(ds_queries["_id"], ds_queries["text"]))

    test_query_texts: list[str] = []
    test_gold_idx: list[int] = []
    for row in ds_qrels:
        if row["score"] <= 0:
            raise ValueError(f"Unexpected non-positive qrel score: {row}")
        test_query_texts.append(query_id_to_text[row["query-id"]])
        test_gold_idx.append(corpus_id_to_idx[row["corpus-id"]])

    query_gold_idx = np.array(test_gold_idx, dtype=np.int64)

    t_embed_start = time.perf_counter()
    corpus_emb = encode_texts(model, corpus_texts, batch_size=BATCH_SIZE)
    query_emb = encode_texts(model, test_query_texts, batch_size=BATCH_SIZE)
    t_embed = time.perf_counter() - t_embed_start

    out_path = DATA_CACHE / "cosqa_20k.npz"
    np.savez(
        out_path,
        corpus_emb=corpus_emb,
        query_emb=query_emb,
        query_gold_idx=query_gold_idx,
    )

    r10 = compute_recall_at_k(corpus_emb, query_emb, query_gold_idx, k=10)
    t_total = time.perf_counter() - t0

    return {
        "npz_path": str(out_path),
        "n_corpus": len(corpus_texts),
        "n_queries": len(test_query_texts),
        "shapes": {
            "corpus_emb": list(corpus_emb.shape),
            "query_emb": list(query_emb.shape),
            "query_gold_idx": list(query_gold_idx.shape),
        },
        "recall_at_10_sanity": round(r10, 4),
        "timings_sec": {
            "embed": round(t_embed, 3),
            "total": round(t_total, 3),
        },
    }


def prepare_flask_and_swebench() -> tuple[dict, dict]:
    """Clone pallets/flask (--depth 600) and summarize SWE-bench_Verified."""
    t0 = time.perf_counter()
    flask_dir = DATA_CACHE / "flask_repo"
    cloned_fresh = False
    if not (flask_dir / ".git").exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "600",
                "https://github.com/pallets/flask.git",
                str(flask_dir),
            ],
            check=True,
        )
        cloned_fresh = True

    rev_count_out = subprocess.check_output(
        ["git", "-C", str(flask_dir), "rev-list", "--count", "HEAD"],
        text=True,
    ).strip()
    t_clone = time.perf_counter() - t0

    t_swe0 = time.perf_counter()
    swe = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    repo_counts = Counter(swe["repo"])
    hunks_per_task = [
        patch.count("\n@@ ") + (1 if patch.startswith("@@ ") else 0)
        for patch in swe["patch"]
    ]
    files_per_task = [patch.count("diff --git ") for patch in swe["patch"]]
    t_swe = time.perf_counter() - t_swe0

    flask_info = {
        "repo": "pallets/flask",
        "path": str(flask_dir),
        "clone_depth": 600,
        "commit_count": int(rev_count_out),
        "cloned_fresh": cloned_fresh,
        "timing_sec": round(t_clone, 3),
    }
    swe_info = {
        "dataset": "princeton-nlp/SWE-bench_Verified",
        "split": "test",
        "n_tasks": len(swe),
        "n_repos": len(repo_counts),
        "repo_task_counts": dict(sorted(repo_counts.items())),
        "total_diff_hunks": int(sum(hunks_per_task)),
        "total_files_touched": int(sum(files_per_task)),
        "mean_hunks_per_task": round(float(np.mean(hunks_per_task)), 3),
        "median_hunks_per_task": float(np.median(hunks_per_task)),
        "max_hunks_per_task": int(np.max(hunks_per_task)),
        "timing_sec": round(t_swe, 3),
    }
    return flask_info, swe_info


def main() -> None:
    t_all = time.perf_counter()
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_kwargs = {"dtype": torch.float16} if device == "mps" else {}
    t_model0 = time.perf_counter()
    model = SentenceTransformer(
        MODEL_NAME,
        trust_remote_code=False,
        device=device,
        model_kwargs=model_kwargs,
    )
    t_model = time.perf_counter() - t_model0

    print(f"Loaded {MODEL_NAME} on {device} (fp16={device == 'mps'}) in {t_model:.2f}s")

    print("\n[1/3] Preparing CodeSearchNet Python 45k...")
    csn_summary = prepare_csn(model)
    print(json.dumps(csn_summary, indent=2))

    print("\n[2/3] Preparing CoSQA 20k...")
    cosqa_summary = prepare_cosqa(model)
    print(json.dumps(cosqa_summary, indent=2))

    print("\n[3/3] Preparing pallets/flask repo and SWE-bench_Verified stats...")
    flask_summary, swe_summary = prepare_flask_and_swebench()
    print(json.dumps({"flask_repo": flask_summary, "swe_bench_verified": swe_summary}, indent=2))

    total_sec = round(time.perf_counter() - t_all, 3)
    summary = {
        "embedding_model": MODEL_NAME,
        "embedding_dim": 384,
        "device": device,
        "model_dtype": "float16" if device == "mps" else "float32",
        "saved_embedding_dtype": "float32",
        "batch_size": BATCH_SIZE,
        "model_load_sec": round(t_model, 3),
        "csn_python_45k": csn_summary,
        "cosqa_20k": cosqa_summary,
        "flask_repo": flask_summary,
        "swe_bench_verified": swe_summary,
        "total_wall_sec": total_sec,
    }

    summary_path = RESULTS_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved summary to {summary_path} (total wall time: {total_sec:.2f}s)")


if __name__ == "__main__":
    main()
