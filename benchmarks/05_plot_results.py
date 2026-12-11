"""Benchmark 05: Generate 4 publication-grade light-mode figures for amund.blog.

Reads:
  - results/filtered_and_ranks.json
  - results/git_churn.json
  - results/pruning_mlx.json

Writes:
  - results/fig_filtered_recall_cliff.png
  - results/fig_borderline_rank_survival.png
  - results/fig_git_churn_drift.png
  - results/fig_certified_exclusion_pruning.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]

# amund.blog light-mode palette
BG_COLOR = "#FFFFFF"
INK_PRIMARY = "#111318"
INK_SECONDARY = "#272B35"
INK_MUTED = "#5C6370"
GRID_COLOR = "#E5E7EB"
SPINE_COLOR = "#D1D5DB"

COLOR_ZARC = "#1B5299"
COLOR_EXACT = "#059669"
COLOR_FAISS = "#DC2626"
COLOR_FAISS_128 = "#991B1B"
COLOR_HNSWLIB = "#D97706"
COLOR_HNSWLIB_ALT = "#B45309"
COLOR_RANDOM = "#6B7280"


def _apply_blog_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": BG_COLOR,
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.85,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK_PRIMARY,
            "axes.titlesize": 12.0,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10.5,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "text.color": INK_PRIMARY,
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E5E7EB",
            "legend.framealpha": 0.94,
            "legend.fontsize": 9.0,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.7,
            "savefig.facecolor": BG_COLOR,
            "savefig.dpi": 220,
        }
    )


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.7, color=GRID_COLOR, alpha=0.9)
    ax.set_axisbelow(True)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        print(f"[warn] Missing input JSON: {path}")
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def _draw_missing_panel(ax: plt.Axes, title: str, message: str) -> None:
    _style_axis(ax)
    ax.set_title(title, pad=10)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=10,
        color=INK_MUTED,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return default


def _format_selectivity_label(raw: Any) -> str:
    s = str(raw).strip()
    low = s.lower()
    if "real" in low or "repo" in low or "github" in low:
        return "Real GitHub\nRepo"
    if low in {"100%", "1.0", "1", "100", "unfiltered"}:
        return "100%"
    if low in {"10%", "0.1", "10"}:
        return "10%"
    if low in {"1%", "0.01", "1.0%"}:
        return "1%"
    if low in {"0.1%", "0.001"}:
        return "0.1%"
    return s


def _extract_selectivity_records(data: dict[str, Any]) -> list[dict[str, Any]]:
    raw = _first_present(
        data,
        (
            "selectivity_sweep",
            "filtered_selectivity",
            "filtered_sweep",
            "part_a_selectivity",
            "part_a",
            "filtered",
            "selectivities",
        ),
    )
    if raw is None:
        return []
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    if isinstance(raw, dict):
        if "records" in raw and isinstance(raw["records"], list):
            return [r for r in raw["records"] if isinstance(r, dict)]
        if "checkpoints" in raw and isinstance(raw["checkpoints"], list):
            return [r for r in raw["checkpoints"] if isinstance(r, dict)]
        records: list[dict[str, Any]] = []
        for k, v in raw.items():
            if isinstance(v, dict):
                rec = dict(v)
                rec.setdefault("label", k)
                records.append(rec)
        return records
    return []


def _extract_method_dict(rec: dict[str, Any]) -> dict[str, Any]:
    methods = rec.get("methods")
    if isinstance(methods, dict):
        return methods
    return rec


def _get_metric(entry: Any, keys: tuple[str, ...]) -> float | None:
    if not isinstance(entry, dict):
        return None
    for k in keys:
        val = entry.get(k)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _get_chain_survival(entry: Any) -> float | None:
    if not isinstance(entry, dict):
        return None
    val = _get_metric(
        entry,
        (
            "empirical_correlated_chain_survival",
            "chain_5hop",
            "chain_5hop_survival",
            "chain_survival_5hop",
            "five_hop_survival",
            "correlated_chain_survival",
        ),
    )
    if val is not None:
        return val
    for nested_key in ("chain_5hop", "chain_stats", "multi_step_chain", "chain"):
        nested = entry.get(nested_key)
        if isinstance(nested, dict):
            val = _get_metric(
                nested,
                (
                    "empirical_correlated_chain_survival",
                    "analytical_grouped_chain_survival",
                    "independent_chain_survival",
                    "survival",
                ),
            )
            if val is not None:
                return val
    return None


def plot_fig1_filtered_recall_cliff(
    filtered_data: dict[str, Any] | None,
    out_path: Path,
) -> Path:
    """Figure 1: Recall@10 vs. Filter Selectivity & 5-Hop Agentic Chain Survival."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    records = _extract_selectivity_records(filtered_data or {})
    if not records:
        _draw_missing_panel(
            ax1,
            "Recall@10 vs. Filter Selectivity",
            "Awaiting results/filtered_and_ranks.json",
        )
        _draw_missing_panel(
            ax2,
            "5-Hop Agentic Retrieval Chain Exact Survival",
            "Awaiting results/filtered_and_ranks.json",
        )
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        return out_path

    x_labels = [
        _format_selectivity_label(
            _first_present(r, ("label", "selectivity_label", "selectivity", "name"), i)
        )
        for i, r in enumerate(records)
    ]
    x = np.arange(len(x_labels))

    method_specs = [
        (
            ("zarc_mlx", "zarc", "certified_exclusion"),
            "Zarc Certified Exclusion (MLX)",
            COLOR_ZARC,
            "o",
            "-",
            2.5,
        ),
        (
            ("faiss_hnsw_ef64", "faiss_ef64", "faiss_hnsw"),
            "Faiss HNSW (ef=64)",
            COLOR_FAISS,
            "s",
            "-",
            2.1,
        ),
        (
            ("faiss_hnsw_ef128", "faiss_ef128"),
            "Faiss HNSW (ef=128)",
            COLOR_FAISS_128,
            "^",
            "--",
            1.9,
        ),
        (
            ("hnswlib_ef64", "hnswlib", "hnswlib_tombstone"),
            "hnswlib (ef=64)",
            COLOR_HNSWLIB,
            "D",
            "-",
            2.1,
        ),
    ]

    _style_axis(ax1, grid_axis="both")
    _style_axis(ax2, grid_axis="both")

    for aliases, display, color, marker, ls, lw in method_specs:
        recalls: list[float] = []
        chains: list[float] = []
        has_recall = False
        has_chain = False
        for rec in records:
            mdict = _extract_method_dict(rec)
            entry = _first_present(mdict, aliases)
            r_val = _get_metric(entry, ("recall_at_10", "Recall@10", "recall10", "recall"))
            c_val = _get_chain_survival(entry)
            if r_val is not None:
                has_recall = True
            if c_val is not None:
                has_chain = True
            elif "zarc" in aliases[0] and r_val is not None:
                c_val = r_val ** 5
                has_chain = True
            recalls.append(np.nan if r_val is None else r_val)
            chains.append(np.nan if c_val is None else c_val)

        if has_recall:
            ax1.plot(
                x,
                recalls,
                label=display,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=6.5,
                zorder=4 if "zarc" in aliases[0] else 3,
            )
        if has_chain:
            ax2.plot(
                x,
                chains,
                label=display,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=6.5,
                zorder=4 if "zarc" in aliases[0] else 3,
            )

    for ax, title, ylabel in (
        (ax1, "Recall@10 vs. Filter Selectivity", "Recall@10 (vs. Exact FP64)"),
        (ax2, "5-Hop Agentic Retrieval Chain Exact Survival", "5-Hop Exact Chain Survival"),
    ):
        ax.set_title(title, pad=10)
        ax.set_xlabel("Filter Selectivity", labelpad=8)
        ax.set_ylabel(ylabel, labelpad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(-0.03, 1.06)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower left")

    fig.suptitle(
        "The Filtered HNSW Recall Cliff & Multi-Hop Agentic Compounding",
        fontsize=13.5,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def _extract_gold_distribution(data: dict[str, Any]) -> list[tuple[str, dict[str, float]]]:
    """Extract (dataset_label, {'1-10': frac, '11-50': frac, '>50': frac})."""
    raw = _first_present(
        data,
        (
            "borderline_datasets",
            "gold_rank_distribution",
            "borderline_survival",
            "part_b_borderline",
            "part_b",
            "datasets",
        ),
    )
    if raw is None:
        return []

    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                items.append((str(k), v))
    elif isinstance(raw, list):
        for idx, v in enumerate(raw):
            if isinstance(v, dict):
                name = str(_first_present(v, ("dataset", "name", "label"), f"Dataset {idx + 1}"))
                items.append((name, v))

    parsed: list[tuple[str, dict[str, float]]] = []
    for raw_name, obj in items:
        low = raw_name.lower()
        if "csn" in low or "codesearchnet" in low:
            label = "CodeSearchNet-45k\n(docstring-stripped)"
        elif "cosqa" in low:
            label = "CoSQA-20k"
        else:
            label = raw_name

        # Support either nested exact_flat / borderline metrics or direct rank_counts.
        src = _first_present(
            obj,
            ("borderline", "gold_distribution", "exact_flat", "exact", "zarc_mlx"),
            default=obj,
        )
        if not isinstance(src, dict):
            src = obj

        counts = src.get("rank_counts") or obj.get("rank_counts")
        if isinstance(counts, dict):
            n_q = float(src.get("n_queries") or sum(counts.values()) or 1.0)
            b_1_10 = float(counts.get("1-10", 0)) / n_q
            b_11_50 = float(
                counts.get("11-50", counts.get("11-25", 0) + counts.get("26-50", 0))
            ) / n_q
            b_gt_50 = float(counts.get(">50", 0)) / n_q
            parsed.append((label, {"1-10": b_1_10, "11-50": b_11_50, ">50": b_gt_50}))
            continue

        b_1_10 = _get_metric(src, ("pct_1_10", "frac_1_10", "1-10"))
        b_11_50 = _get_metric(src, ("pct_11_50", "frac_11_50", "11-50"))
        b_gt_50 = _get_metric(src, ("pct_gt_50", "frac_gt_50", ">50"))
        if b_1_10 is not None and b_11_50 is not None and b_gt_50 is not None:
            scale = 100.0 if max(b_1_10, b_11_50, b_gt_50) > 1.01 else 1.0
            parsed.append(
                (
                    label,
                    {
                        "1-10": b_1_10 / scale,
                        "11-50": b_11_50 / scale,
                        ">50": b_gt_50 / scale,
                    },
                )
            )
    return parsed


def _extract_rank_band_series(
    data: dict[str, Any],
) -> tuple[list[str], list[tuple[str, list[float], str, str]]]:
    """Extract rank-band recall series across 1-10, 11-25, 26-50 under 1% and 0.1%."""
    bands = ["1-10", "11-25", "26-50"]
    raw_bands = _first_present(
        data,
        ("rank_band_recall", "rank_bands", "part_c_rank_bands", "part_c"),
    )
    series: list[tuple[str, list[float], str, str]] = []

    def _collect_from_container(container: dict[str, Any], suffix: str, hatch: str) -> None:
        mdict = _extract_method_dict(container)
        specs = [
            (("zarc_mlx", "zarc"), f"Zarc ({suffix})", COLOR_ZARC),
            (("faiss_hnsw_ef64", "faiss_ef64", "faiss_hnsw"), f"Faiss HNSW ef=64 ({suffix})", COLOR_FAISS),
            (("hnswlib_ef64", "hnswlib"), f"hnswlib ef=64 ({suffix})", COLOR_HNSWLIB),
        ]
        for aliases, disp, color in specs:
            entry = _first_present(mdict, aliases)
            if not isinstance(entry, dict):
                continue
            band_obj = _first_present(
                entry, ("rank_band_recall", "survival_by_band", "bands"), default=entry
            )
            if not isinstance(band_obj, dict):
                continue
            vals = [band_obj.get(b) for b in bands]
            if all(isinstance(v, (int, float)) for v in vals):
                series.append((disp, [float(v) for v in vals], color, hatch))

    if isinstance(raw_bands, dict):
        matched_sub = False
        for key, suffix, hatch in (
            ("1%", "1% repo", ""),
            ("0.01", "1% repo", ""),
            ("1pct", "1% repo", ""),
            ("0.1%", "0.1% repo", "//"),
            ("0.001", "0.1% repo", "//"),
            ("0.1pct", "0.1% repo", "//"),
        ):
            if key in raw_bands and isinstance(raw_bands[key], dict):
                _collect_from_container(raw_bands[key], suffix, hatch)
                matched_sub = True
        if not matched_sub:
            _collect_from_container(raw_bands, "1% repo", "")

    if not series:
        # Fallback: extract rank_band_recall directly from selectivity sweep 1% & 0.1%.
        for rec in _extract_selectivity_records(data):
            lbl = _format_selectivity_label(
                _first_present(rec, ("label", "selectivity_label", "selectivity"), "")
            )
            if lbl == "1%":
                _collect_from_container(rec, "1% repo", "")
            elif lbl == "0.1%":
                _collect_from_container(rec, "0.1% repo", "//")

    return bands, series


def plot_fig2_borderline_rank_survival(
    filtered_data: dict[str, Any] | None,
    out_path: Path,
) -> Path:
    """Figure 2: Gold function rank distribution & Top-50 rank-band recall."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    data = filtered_data or {}
    gold_dist = _extract_gold_distribution(data)
    bands, band_series = _extract_rank_band_series(data)

    if gold_dist:
        _style_axis(ax1, grid_axis="y")
        ds_labels = [d[0] for d in gold_dist]
        x = np.arange(len(ds_labels))
        width = 0.46
        v_1_10 = np.array([d[1]["1-10"] * 100.0 for d in gold_dist])
        v_11_50 = np.array([d[1]["11-50"] * 100.0 for d in gold_dist])
        v_gt_50 = np.array([d[1][">50"] * 100.0 for d in gold_dist])

        ax1.bar(x, v_1_10, width, label="Rank 1–10 (Top-10)", color=COLOR_EXACT)
        ax1.bar(
            x,
            v_11_50,
            width,
            bottom=v_1_10,
            label="Rank 11–50 (Borderline Reranker Zone)",
            color=COLOR_ZARC,
        )
        ax1.bar(
            x,
            v_gt_50,
            width,
            bottom=v_1_10 + v_11_50,
            label="Rank >50",
            color="#D1D5DB",
        )
        for i in range(len(ds_labels)):
            if v_1_10[i] >= 6.0:
                ax1.text(
                    x[i],
                    v_1_10[i] / 2.0,
                    f"{v_1_10[i]:.1f}%",
                    ha="center",
                    va="center",
                    color="#FFFFFF",
                    fontsize=9.5,
                    fontweight="semibold",
                )
            if v_11_50[i] >= 6.0:
                ax1.text(
                    x[i],
                    v_1_10[i] + v_11_50[i] / 2.0,
                    f"{v_11_50[i]:.1f}%",
                    ha="center",
                    va="center",
                    color="#FFFFFF",
                    fontsize=9.5,
                    fontweight="semibold",
                )
            if v_gt_50[i] >= 6.0:
                ax1.text(
                    x[i],
                    v_1_10[i] + v_11_50[i] + v_gt_50[i] / 2.0,
                    f"{v_gt_50[i]:.1f}%",
                    ha="center",
                    va="center",
                    color=INK_PRIMARY,
                    fontsize=9.5,
                    fontweight="semibold",
                )

        ax1.set_title("Where True Gold Code Functions Land in Cosine Space", pad=10)
        ax1.set_ylabel("Share of Queries (%)", labelpad=8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(ds_labels)
        ax1.set_ylim(0, 108)
        ax1.legend(loc="upper right")
    else:
        _draw_missing_panel(
            ax1,
            "Where True Gold Code Functions Land in Cosine Space",
            "Awaiting gold rank distribution in results/filtered_and_ranks.json",
        )

    if band_series:
        _style_axis(ax2, grid_axis="y")
        x2 = np.arange(len(bands))
        n_s = len(band_series)
        bar_w = min(0.22, 0.78 / max(1, n_s))
        offsets = (np.arange(n_s) - (n_s - 1) / 2.0) * bar_w
        for idx, (label, vals, color, hatch) in enumerate(band_series):
            ax2.bar(
                x2 + offsets[idx],
                vals,
                bar_w * 0.92,
                label=label,
                color=color,
                hatch=hatch,
                edgecolor="#FFFFFF" if hatch else color,
                linewidth=0.6,
            )
        ax2.set_title("Rank-Band Recall Inside Top-50 Pool (1% & 0.1% Repo)", pad=10)
        ax2.set_xlabel("Exact Cosine Rank Band", labelpad=8)
        ax2.set_ylabel("Recall in Top-50 Pool", labelpad=8)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([f"Rank {b}" for b in bands])
        ax2.set_ylim(0, 1.08)
        ax2.legend(loc="lower left", ncol=2 if n_s > 3 else 1, fontsize=8.0)
    else:
        _draw_missing_panel(
            ax2,
            "Rank-Band Recall Inside Top-50 Pool (1% & 0.1% Repo)",
            "Awaiting rank-band recall in results/filtered_and_ranks.json",
        )

    fig.suptitle(
        "Borderline Rank Survival for Two-Stage Code Rerankers",
        fontsize=13.5,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def plot_fig3_git_churn_drift(
    churn_data: dict[str, Any] | None,
    out_path: Path,
) -> Path:
    """Figure 3: Monorepo 0%->50% live churn & real pallets/flask AST replay."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    if not churn_data:
        _draw_missing_panel(
            ax1,
            "Filtered Recall@10 Under 0% → 50% Live Commit Churn",
            "Awaiting results/git_churn.json",
        )
        _draw_missing_panel(
            ax2,
            "Real pallets/flask Git-Log Tree-sitter AST Replay",
            "Awaiting results/git_churn.json",
        )
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        return out_path

    method_styles = [
        ("zarc_mlx", "Zarc Certified Exclusion (MLX)", COLOR_ZARC, "o", "-", 2.5),
        ("faiss_hnsw_ef64", "Faiss HNSW (ef=64)", COLOR_FAISS, "s", "-", 2.1),
        ("hnswlib_tombstone", "hnswlib (tombstones)", COLOR_HNSWLIB, "D", "-", 2.1),
        ("hnswlib_replace", "hnswlib (replace_deleted)", COLOR_HNSWLIB_ALT, "^", "--", 2.0),
    ]

    # Left panel: Part B monorepo churn (0% -> 50%)
    part_b = churn_data.get("part_b_monorepo_churn", {})
    ckpts_b = part_b.get("checkpoints", [])
    if ckpts_b:
        _style_axis(ax1, grid_axis="both")
        x_b = [float(c["churn_pct"]) for c in ckpts_b]
        for key, label, color, marker, ls, lw in method_styles:
            ys = [
                c.get("filtered", {}).get(key, {}).get("recall_at_10", np.nan)
                for c in ckpts_b
            ]
            if not all(np.isnan(y) for y in ys):
                ax1.plot(
                    x_b,
                    ys,
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    linewidth=lw,
                    markersize=6.0,
                    zorder=4 if key == "zarc_mlx" else 3,
                )
        ax1.set_title("Filtered Recall@10 Under 0% → 50% Live Commit Churn", pad=10)
        ax1.set_xlabel("Cumulative Corpus Churn (%)", labelpad=8)
        ax1.set_ylabel("Filtered Recall@10 (1% Selectivity)", labelpad=8)
        ax1.set_xticks(x_b)
        ax1.set_xticklabels([f"{int(round(v))}%" for v in x_b])
        ax1.set_ylim(-0.03, 1.06)
        if ax1.get_legend_handles_labels()[0]:
            ax1.legend(loc="lower left")
    else:
        _draw_missing_panel(
            ax1,
            "Filtered Recall@10 Under 0% → 50% Live Commit Churn",
            "Missing part_b_monorepo_churn checkpoints",
        )

    # Right panel: Part A real pallets/flask git-log AST replay (Recall@10 & latency)
    part_a = churn_data.get("part_a_flask_git_churn", {})
    ckpts_a = part_a.get("checkpoints", [])
    if ckpts_a:
        _style_axis(ax2, grid_axis="both")
        x_a = [float(c["commit_fraction"]) * 100.0 for c in ckpts_a]
        ax2_lat = ax2.twinx()
        ax2_lat.spines["top"].set_visible(False)
        ax2_lat.spines["right"].set_color(SPINE_COLOR)
        ax2_lat.tick_params(axis="y", colors=INK_MUTED, labelsize=9.0)

        h1_list: list[Any] = []
        for key, label, color, marker, ls, lw in method_styles:
            recalls = [
                c.get("methods", {}).get(key, {}).get("recall_at_10", np.nan)
                for c in ckpts_a
            ]
            latencies = [
                c.get("methods", {}).get(key, {}).get("query_ms_per_100q", np.nan)
                for c in ckpts_a
            ]
            if not all(np.isnan(y) for y in recalls):
                (line,) = ax2.plot(
                    x_a,
                    recalls,
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    linewidth=lw,
                    markersize=6.0,
                    zorder=4 if key == "zarc_mlx" else 3,
                )
                h1_list.append(line)
            if not all(np.isnan(y) for y in latencies):
                ax2_lat.plot(
                    x_a,
                    latencies,
                    color=color,
                    linestyle=":",
                    linewidth=1.4,
                    alpha=0.72,
                )

        # Dummy line for latency legend clarity
        (lat_proxy,) = ax2.plot(
            [], [], color=INK_MUTED, linestyle=":", linewidth=1.6, label="Latency (ms / 100q, right axis)"
        )
        h1_list.append(lat_proxy)

        ax2.set_title("Real pallets/flask Git-Log Tree-sitter AST Replay", pad=10)
        ax2.set_xlabel("Replayed Commit Log Progress (%)", labelpad=8)
        ax2.set_ylabel("Recall@10 (Targeted Repo Filter)", labelpad=8)
        ax2_lat.set_ylabel("Query Latency (ms / 100q)", color=INK_MUTED, labelpad=8)
        ax2.set_xticks(x_a)
        ax2.set_xticklabels([f"{int(round(v))}%" for v in x_a])
        ax2.set_ylim(-0.03, 1.06)
        ax2.legend(handles=h1_list, loc="lower left", fontsize=8.2)
    else:
        _draw_missing_panel(
            ax2,
            "Real pallets/flask Git-Log Tree-sitter AST Replay",
            "Missing part_a_flask_git_churn checkpoints",
        )

    fig.suptitle(
        "Retrieval Stability Under Continuous Codebase Churn",
        fontsize=13.5,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def _extract_pruning_curves(data: dict[str, Any]) -> list[tuple[str, str, list[int], list[float], list[float]]]:
    """Extract (label, color, widths, pruned_rates, verified_rates) from pruning_mlx.json."""
    raw = _first_present(
        data,
        ("width_sweep", "pruning_by_width", "part_a_pruning", "part_a", "pruning"),
    )
    if raw is None:
        return []

    dataset_map: dict[str, list[dict[str, Any]]] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, list):
                dataset_map[str(k)] = [r for r in v if isinstance(r, dict)]
            elif isinstance(v, dict) and "records" in v and isinstance(v["records"], list):
                dataset_map[str(k)] = [r for r in v["records"] if isinstance(r, dict)]
    elif isinstance(raw, list):
        for r in raw:
            if isinstance(r, dict):
                ds = str(_first_present(r, ("dataset", "corpus", "name"), "dataset"))
                dataset_map.setdefault(ds, []).append(r)

    curves: list[tuple[str, str, list[int], list[float], list[float]]] = []
    for ds_name, rows in dataset_map.items():
        low = ds_name.lower()
        if "csn" in low or "codesearchnet" in low:
            disp, color = "CodeSearchNet-45k", COLOR_ZARC
        elif "cosqa" in low:
            disp, color = "CoSQA-20k", COLOR_EXACT
        elif "rand" in low or "uniform" in low:
            disp, color = "Uniform Random (45k)", COLOR_RANDOM
        else:
            disp, color = ds_name, COLOR_HNSWLIB

        pts: list[tuple[int, float, float]] = []
        for r in rows:
            w = _first_present(r, ("width", "m", "pca_width"))
            p_rate = _get_metric(r, ("pruned_rate", "pruning_rate", "prune_rate"))
            v_rate = _get_metric(r, ("verified_rate", "verify_rate"))
            if w is not None and p_rate is not None:
                pts.append(
                    (
                        int(w),
                        float(p_rate),
                        float(v_rate) if v_rate is not None else max(0.0, 1.0 - float(p_rate)),
                    )
                )
        if pts:
            pts.sort(key=lambda t: t[0])
            curves.append(
                (
                    disp,
                    color,
                    [t[0] for t in pts],
                    [t[1] for t in pts],
                    [t[2] for t in pts],
                )
            )
    return curves


def _extract_scaling_curves(data: dict[str, Any]) -> tuple[list[int], dict[str, list[float]]]:
    """Extract corpus sizes N and ms latencies for MLX screen, NumPy screen, and Exact Flat MLX."""
    raw = _first_present(
        data,
        ("latency_scaling", "scaling", "part_b_scaling", "part_b", "unified_memory_scaling"),
    )
    if raw is None:
        return [], {}

    rows: list[dict[str, Any]] = []
    if isinstance(raw, list):
        rows = [r for r in raw if isinstance(r, dict)]
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                rec = dict(v)
                if "n" not in rec and "corpus_size" not in rec:
                    try:
                        rec["n"] = int(k)
                    except ValueError:
                        pass
                rows.append(rec)

    parsed_rows: list[tuple[int, dict[str, Any]]] = []
    for r in rows:
        n_val = _first_present(r, ("n", "n_vectors", "corpus_size", "N"))
        if n_val is not None:
            parsed_rows.append((int(n_val), r))
    parsed_rows.sort(key=lambda t: t[0])
    if not parsed_rows:
        return [], {}

    ns = [t[0] for t in parsed_rows]
    series_specs = {
        "Zarc MLX GPU Screen": (
            ("zarc_mlx", "zarc_mlx_screen", "mlx_screen"),
            ("total_ms_per_100q", "query_ms_per_100q", "total_ms", "screen_ms", "ms"),
        ),
        "Zarc NumPy CPU Screen": (
            ("zarc_numpy", "zarc_cpu", "numpy_screen"),
            ("total_ms_per_100q", "query_ms_per_100q", "total_ms", "screen_ms", "ms"),
        ),
        "Exact Flat MLX": (
            ("exact_flat_mlx", "exact_mlx", "flat_mlx"),
            ("total_ms_per_100q", "query_ms_per_100q", "total_ms", "ms"),
        ),
    }
    out: dict[str, list[float]] = {}
    for label, (method_keys, metric_keys) in series_specs.items():
        vals: list[float] = []
        any_valid = False
        for _, r in parsed_rows:
            mdict = _extract_method_dict(r)
            entry = _first_present(mdict, method_keys)
            v = _get_metric(entry, metric_keys)
            if v is None:
                # Also check flattened keys on row itself
                for mk in method_keys:
                    v_flat = r.get(f"{mk}_ms")
                    if isinstance(v_flat, (int, float)):
                        v = float(v_flat)
                        break
            if v is not None:
                any_valid = True
            vals.append(np.nan if v is None else v)
        if any_valid:
            out[label] = vals
    return ns, out


def plot_fig4_certified_exclusion_pruning(
    pruning_data: dict[str, Any] | None,
    out_path: Path,
) -> Path:
    """Figure 4: Certified Exclusion pruning vs. PCA width & MLX scaling latency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    data = pruning_data or {}
    curves = _extract_pruning_curves(data)
    if curves:
        _style_axis(ax1, grid_axis="both")
        all_widths = sorted({w for c in curves for w in c[2]})
        for disp, color, widths, pruned, verified in curves:
            ax1.plot(
                widths,
                [p * 100.0 for p in pruned],
                label=f"{disp} — Pruned",
                color=color,
                marker="o",
                linestyle="-",
                linewidth=2.3,
                markersize=5.8,
            )
            ax1.plot(
                widths,
                [v * 100.0 for v in verified],
                label=f"{disp} — Verified",
                color=color,
                marker="x",
                linestyle="--",
                linewidth=1.5,
                alpha=0.8,
                markersize=5.5,
            )
        ax1.set_title("Certified Pruning & Verification Rate vs. PCA Width m", pad=10)
        ax1.set_xlabel("PCA Projection Width m", labelpad=8)
        ax1.set_ylabel("Percentage of Candidates (%)", labelpad=8)
        ax1.set_xticks(all_widths)
        ax1.set_ylim(-3, 106)
        ax1.legend(loc="center right", fontsize=8.0)
    else:
        _draw_missing_panel(
            ax1,
            "Certified Pruning & Verification Rate vs. PCA Width m",
            "Awaiting results/pruning_mlx.json",
        )

    ns, scaling_series = _extract_scaling_curves(data)
    if ns and scaling_series:
        _style_axis(ax2, grid_axis="both")
        style_map = {
            "Zarc MLX GPU Screen": (COLOR_ZARC, "o", "-"),
            "Zarc NumPy CPU Screen": (COLOR_HNSWLIB, "s", "--"),
            "Exact Flat MLX": (COLOR_EXACT, "^", "-"),
        }
        for label, vals in scaling_series.items():
            color, marker, ls = style_map.get(label, (INK_PRIMARY, "o", "-"))
            ax2.plot(
                ns,
                vals,
                label=label,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.3,
                markersize=6.0,
            )
        ax2.set_yscale("log")
        ax2.set_title("Apple Silicon Unified-Memory Screening Latency", pad=10)
        ax2.set_xlabel("Corpus Size N (Vectors)", labelpad=8)
        ax2.set_ylabel("Latency (ms, log scale)", labelpad=8)
        ax2.set_xticks(ns)
        ax2.set_xticklabels([f"{n // 1000}k" if n >= 1000 else str(n) for n in ns])
        ax2.legend(loc="upper left")
    else:
        _draw_missing_panel(
            ax2,
            "Apple Silicon Unified-Memory Screening Latency",
            "Awaiting results/pruning_mlx.json",
        )

    fig.suptitle(
        "Why Certified Exclusion Works on Real Code Embeddings & Apple Silicon MLX",
        fontsize=13.5,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot publication-grade light-mode benchmark charts for amund.blog."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory containing JSON benchmark outputs and destination PNGs",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute() and not results_dir.exists():
        results_dir = REPO_ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    _apply_blog_style()

    filtered_data = _load_json(results_dir / "filtered_and_ranks.json")
    churn_data = _load_json(results_dir / "git_churn.json")
    pruning_data = _load_json(results_dir / "pruning_mlx.json")

    saved = [
        plot_fig1_filtered_recall_cliff(
            filtered_data, results_dir / "fig_filtered_recall_cliff.png"
        ),
        plot_fig2_borderline_rank_survival(
            filtered_data, results_dir / "fig_borderline_rank_survival.png"
        ),
        plot_fig3_git_churn_drift(
            churn_data, results_dir / "fig_git_churn_drift.png"
        ),
        plot_fig4_certified_exclusion_pruning(
            pruning_data, results_dir / "fig_certified_exclusion_pruning.png"
        ),
    ]
    for path in saved:
        print(f"Saved figure: {path}")


if __name__ == "__main__":
    main()
