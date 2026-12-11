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
import matplotlib.ticker as mticker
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
COLOR_COSQA = "#0D9488"


def _apply_blog_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": BG_COLOR,
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK_PRIMARY,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "text.color": INK_PRIMARY,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial"],
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E5E7EB",
            "legend.framealpha": 0.95,
            "legend.fontsize": 8.5,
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


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required input JSON not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _annotate_box(
    ax: plt.Axes,
    text: str,
    xy: tuple[float, float],
    xytext: tuple[float, float],
    color: str = INK_PRIMARY,
    border_color: str = SPINE_COLOR,
    arrow: bool = True,
    ha: str = "left",
    va: str = "center",
    fontsize: float = 8.2,
    zorder: int = 8,
) -> None:
    arrowprops = (
        dict(arrowstyle="->", color=border_color, lw=1.1, shrinkA=2, shrinkB=4)
        if arrow
        else None
    )
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=color,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#F9FAFB",
            edgecolor=border_color,
            linewidth=0.9,
            alpha=0.96,
        ),
        arrowprops=arrowprops,
        zorder=zorder,
    )


def plot_fig1_filtered_recall_cliff(
    filtered_data: dict[str, Any],
    out_path: Path,
) -> Path:
    """Figure 1: Recall@10 & Recall@50 vs. Filter Selectivity & 5-Hop Chain Survival."""
    part_a = filtered_data["part_a_filtered_retrieval_cliff"]
    regimes = part_a["regimes"]
    n_repos = int(part_a.get("n_real_repos", 1359))

    regime_order = [
        ("unfiltered", "Unfiltered"),
        ("sel_10pct", "10%"),
        ("sel_1pct", "1%"),
        ("sel_0.1pct", "0.1%"),
        ("real_github_repo", "Real GitHub\nRepo"),
    ]
    x = np.arange(len(regime_order))
    x_labels = [lbl for _, lbl in regime_order]

    def _series(method: str, field: str) -> list[float]:
        return [float(regimes[rk]["indices"][method][field]) for rk, _ in regime_order]

    def _chain(method: str) -> list[float]:
        return [
            float(regimes[rk]["indices"][method]["multi_step_5hop"]["empirical_correlated_chain_survival"])
            * 100.0
            for rk, _ in regime_order
        ]

    zarc_r10 = _series("zarc_mlx", "recall_at_10")
    faiss64_r10 = _series("faiss_hnsw_ef64", "recall_at_10")
    faiss64_r50 = _series("faiss_hnsw_ef64", "recall_at_50")
    faiss128_r10 = _series("faiss_hnsw_ef128", "recall_at_10")
    hnswlib_r10 = _series("hnswlib_ef64", "recall_at_10")

    zarc_qps_repo = float(regimes["real_github_repo"]["indices"]["zarc_mlx"]["batch_qps"])
    faiss64_qps_repo = float(regimes["real_github_repo"]["indices"]["faiss_hnsw_ef64"]["batch_qps"])
    hnswlib_qps_unfiltered = float(regimes["unfiltered"]["indices"]["hnswlib_ef64"]["batch_qps"])
    hnswlib_qps_repo = float(regimes["real_github_repo"]["indices"]["hnswlib_ef64"]["batch_qps"])
    hnswlib_slowdown = hnswlib_qps_unfiltered / hnswlib_qps_repo

    zarc_chain = _chain("zarc_mlx")
    faiss64_chain = _chain("faiss_hnsw_ef64")
    faiss128_chain = _chain("faiss_hnsw_ef128")
    hnswlib_chain = _chain("hnswlib_ef64")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)

    # Left Panel: Recall@10 & Recall@50 vs Filter Selectivity
    _style_axis(ax1, grid_axis="both")
    ax1.plot(
        x, zarc_r10, label="Zarc Certified Exclusion (MLX, R@10 & R@50)",
        color=COLOR_ZARC, marker="o", linestyle="-", linewidth=2.6, markersize=6.8, zorder=5,
    )
    ax1.plot(
        x, hnswlib_r10, label="hnswlib (ef=64, R@10)",
        color=COLOR_HNSWLIB, marker="D", linestyle=":", linewidth=2.1, markersize=5.8, zorder=4,
    )
    ax1.plot(
        x, faiss128_r10, label="Faiss HNSW (ef=128, R@10)",
        color=COLOR_FAISS_128, marker="^", linestyle="-.", linewidth=2.0, markersize=6.2, zorder=3,
    )
    ax1.plot(
        x, faiss64_r10, label="Faiss HNSW (ef=64, R@10)",
        color=COLOR_FAISS, marker="s", linestyle="-", linewidth=2.2, markersize=6.0, zorder=3,
    )
    ax1.plot(
        x, faiss64_r50, label="Faiss HNSW (ef=64, R@50)",
        color=COLOR_FAISS, marker="s", linestyle="--", linewidth=1.8, markersize=5.2, alpha=0.85, zorder=2,
    )

    _annotate_box(
        ax1,
        f"hnswlib drops {hnswlib_slowdown:.0f}x in speed\n"
        f"({hnswlib_qps_repo:.1f} QPS vs Zarc {zarc_qps_repo:,.0f} QPS)\n"
        f"to hold recall",
        xy=(4.0, hnswlib_r10[-1]),
        xytext=(1.75, 0.72),
        color=COLOR_HNSWLIB_ALT,
        border_color=COLOR_HNSWLIB,
        ha="left",
    )

    ax1.text(4.08, faiss128_r10[-1], f"{faiss128_r10[-1]:.3f}", va="center", ha="left", fontsize=8.5, color=COLOR_FAISS_128, fontweight="bold")
    ax1.text(4.08, faiss64_r10[-1], f"{faiss64_r10[-1]:.3f}", va="center", ha="left", fontsize=8.5, color=COLOR_FAISS, fontweight="bold")
    ax1.text(4.08, faiss64_r50[-1], f"{faiss64_r50[-1]:.3f}", va="center", ha="left", fontsize=8.5, color=COLOR_FAISS, fontweight="bold")

    ax1.set_title(f"Recall@10 & Recall@50 vs. Filter Selectivity (CSN-45k, {n_repos:,} repos)", pad=10)
    ax1.set_xlabel("Filter Selectivity Regime", labelpad=8)
    ax1.set_ylabel("Recall vs. Exact FP64", labelpad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlim(-0.2, 4.48)
    ax1.set_ylim(-0.03, 1.07)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.legend(loc="lower left", fontsize=8.1)

    # Right Panel: 5-Hop Agentic Chain Exact Survival (%) + QPS callout
    _style_axis(ax2, grid_axis="both")
    ax2.plot(
        x, zarc_chain, label="Zarc Certified Exclusion (MLX)",
        color=COLOR_ZARC, marker="o", linestyle="-", linewidth=2.6, markersize=6.8, zorder=5,
    )
    ax2.plot(
        x, hnswlib_chain, label="hnswlib (ef=64)",
        color=COLOR_HNSWLIB, marker="D", linestyle=":", linewidth=2.1, markersize=5.8, zorder=4,
    )
    ax2.plot(
        x, faiss128_chain, label="Faiss HNSW (ef=128)",
        color=COLOR_FAISS_128, marker="^", linestyle="-.", linewidth=2.0, markersize=6.2, zorder=3,
    )
    ax2.plot(
        x, faiss64_chain, label="Faiss HNSW (ef=64)",
        color=COLOR_FAISS, marker="s", linestyle="-", linewidth=2.2, markersize=6.0, zorder=3,
    )

    ax2.text(4.08, zarc_chain[-1] - 1.0, f"{zarc_chain[-1]:.0f}%", va="center", ha="left", fontsize=8.5, color=COLOR_ZARC, fontweight="bold")
    ax2.text(4.08, faiss128_chain[-1] + 1.5, f"{faiss128_chain[-1]:.1f}%", va="center", ha="left", fontsize=8.5, color=COLOR_FAISS_128, fontweight="bold")
    ax2.text(4.08, faiss64_chain[-1] - 1.5, f"{faiss64_chain[-1]:.1f}%", va="center", ha="left", fontsize=8.5, color=COLOR_FAISS, fontweight="bold")

    _annotate_box(
        ax2,
        "Real GitHub Repo Throughput:\n"
        f"  Zarc (MLX):  {zarc_qps_repo:,.0f} QPS\n"
        f"  Faiss ef=64: {faiss64_qps_repo:,.0f} QPS\n"
        f"  hnswlib:     {hnswlib_qps_repo:,.0f} QPS",
        xy=(4.0, 52.0),
        xytext=(1.75, 42.0),
        color=INK_PRIMARY,
        border_color=COLOR_ZARC,
        arrow=False,
        ha="left",
        fontsize=8.2,
    )

    ax2.set_title("5-Hop Agentic Chain Exact Survival & Real-Repo QPS", pad=10)
    ax2.set_xlabel("Filter Selectivity Regime", labelpad=8)
    ax2.set_ylabel("5-Hop Exact Chain Survival (%)", labelpad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlim(-0.2, 4.48)
    ax2.set_ylim(-3.0, 107.0)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.legend(loc="upper right", bbox_to_anchor=(0.98, 0.91), fontsize=8.1)

    fig.suptitle(
        "The Filtered HNSW Recall Cliff & Multi-Hop Agentic Compounding (CodeSearchNet-45k)",
        fontsize=13.0,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def plot_fig2_borderline_rank_survival(
    filtered_data: dict[str, Any],
    out_path: Path,
) -> Path:
    """Figure 2: Gold function rank distribution & Top-50 rank-band recall."""
    part_a = filtered_data["part_a_filtered_retrieval_cliff"]
    part_b = filtered_data["part_b_cosqa_borderline_audit"]

    csn_bg = part_a["regimes"]["unfiltered"]["indices"]["zarc_mlx"]["borderline_gold_survival"]
    cosqa_unf_bg = part_b["regimes"]["unfiltered"]["indices"]["zarc_mlx"]["borderline_gold_survival"]
    cosqa_1pct_bg = part_b["regimes"]["sel_1pct_kmeans100"]["indices"]["zarc_mlx"]["borderline_gold_survival"]

    datasets = [
        ("CodeSearchNet-45k\n(docstring-stripped)", csn_bg),
        ("CoSQA-20k\n(unfiltered)", cosqa_unf_bg),
        ("CoSQA-20k\n(1% cluster)", cosqa_1pct_bg),
    ]
    rank_bands_gold = [
        ("1-10", "Rank 1-10", COLOR_EXACT),
        ("11-25", "Borderline 11-25", COLOR_ZARC),
        ("26-50", "Borderline 26-50", "#60A5FA"),
        (">50", "Rank >50", "#9CA3AF"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)

    # Left Panel: Grouped bar chart of exact cosine rank distribution
    _style_axis(ax1, grid_axis="y")
    x1 = np.arange(len(datasets))
    n_b = len(rank_bands_gold)
    bar_w1 = 0.19
    offsets1 = (np.arange(n_b) - (n_b - 1) / 2.0) * bar_w1

    for idx, (band_key, band_lbl, color) in enumerate(rank_bands_gold):
        pcts = [
            100.0 * float(bg["rank_counts"][band_key]) / float(bg["n_queries"])
            for _, bg in datasets
        ]
        bars = ax1.bar(
            x1 + offsets1[idx],
            pcts,
            bar_w1 * 0.92,
            label=band_lbl,
            color=color,
            edgecolor=color,
            linewidth=0.5,
            zorder=3,
        )
        for bar, val in zip(bars, pcts):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.3,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=INK_PRIMARY,
                fontweight="bold",
            )

    ax1.set_title("Where True Gold Code Functions Land in Exact Cosine Space", pad=10)
    ax1.set_ylabel("Share of Queries (%)", labelpad=8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([d[0] for d in datasets])
    ax1.set_ylim(0, 96)
    ax1.legend(loc="upper right", fontsize=8.3)

    # Right Panel: Rank-Band Recall Inside Top-50 Pool under Real GitHub Repo Filter
    _style_axis(ax2, grid_axis="y")
    repo_indices = part_a["regimes"]["real_github_repo"]["indices"]
    n_repos = int(part_a.get("n_real_repos", 1359))
    bands = ["1-10", "11-25", "26-50"]
    x2 = np.arange(len(bands))
    method_specs = [
        ("zarc_mlx", "Zarc (MLX)", COLOR_ZARC),
        ("faiss_hnsw_ef128", "Faiss HNSW (ef=128)", COLOR_FAISS_128),
        ("faiss_hnsw_ef64", "Faiss HNSW (ef=64)", COLOR_FAISS),
    ]
    bar_w2 = 0.24
    offsets2 = (np.arange(len(method_specs)) - (len(method_specs) - 1) / 2.0) * bar_w2

    for idx, (mkey, mlabel, color) in enumerate(method_specs):
        vals = [float(repo_indices[mkey]["rank_band_recall"][b]) for b in bands]
        bars = ax2.bar(
            x2 + offsets2[idx],
            vals,
            bar_w2 * 0.92,
            label=mlabel,
            color=color,
            edgecolor=color,
            linewidth=0.5,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.018,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                color=INK_PRIMARY,
                fontweight="bold",
            )

    ax2.set_title(f"Rank-Band Recall Inside Top-50 Pool (Real GitHub Repo, {n_repos:,} repos)", pad=10)
    ax2.set_xlabel("Exact Cosine Rank Band", labelpad=8)
    ax2.set_ylabel("Recall in Top-50 Pool", labelpad=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"Rank {b}" for b in bands])
    ax2.set_ylim(0, 1.22)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.legend(loc="upper center", ncol=3, fontsize=8.2, columnspacing=1.0)

    fig.suptitle(
        "Borderline Rank Survival for Two-Stage Code Rerankers",
        fontsize=13.0,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def plot_fig3_git_churn_drift(
    churn_data: dict[str, Any],
    out_path: Path,
) -> Path:
    """Figure 3: Monorepo 0% to 50% live churn & real pallets/flask AST replay."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)

    # Left Panel: Part B monorepo churn (0% to 50%)
    part_b = churn_data["part_b_monorepo_churn"]
    ckpts_b = part_b["checkpoints"]
    x_b = [float(c["churn_pct"]) for c in ckpts_b]

    method_styles_b = [
        ("zarc_mlx", "Zarc Certified Exclusion (MLX)", COLOR_ZARC, "o", "-", 2.6, 5),
        ("hnswlib_tombstone", "hnswlib (tombstones)", COLOR_HNSWLIB, "D", ":", 2.1, 4),
        ("hnswlib_replace", "hnswlib (replace_deleted)", COLOR_HNSWLIB_ALT, "^", "--", 2.0, 3),
        ("faiss_hnsw_ef64", "Faiss HNSW (ef=64)", COLOR_FAISS, "s", "-", 2.3, 4),
    ]

    _style_axis(ax1, grid_axis="both")
    for key, label, color, marker, ls, lw, z in method_styles_b:
        ys = [float(c["filtered"][key]["recall_at_10"]) for c in ckpts_b]
        ax1.plot(
            x_b, ys, label=label, color=color, marker=marker,
            linestyle=ls, linewidth=lw, markersize=6.0, zorder=z,
        )

    faiss_start = float(ckpts_b[0]["filtered"]["faiss_hnsw_ef64"]["recall_at_10"])
    faiss_end = float(ckpts_b[-1]["filtered"]["faiss_hnsw_ef64"]["recall_at_10"])
    zarc_end_ms = float(ckpts_b[-1]["filtered"]["zarc_mlx"]["query_ms_per_100q"])
    tomb_end_ms = float(ckpts_b[-1]["filtered"]["hnswlib_tombstone"]["query_ms_per_100q"])
    repl_end_ms = float(ckpts_b[-1]["filtered"]["hnswlib_replace"]["query_ms_per_100q"])

    ax1.text(0.5, faiss_start + 0.035, f"{faiss_start:.3f}", fontsize=8.4, color=COLOR_FAISS, fontweight="bold")
    ax1.text(49.5, faiss_end + 0.035, f"{faiss_end:.3f}", ha="right", fontsize=8.4, color=COLOR_FAISS, fontweight="bold")

    _annotate_box(
        ax1,
        f"hnswlib holds 1.000 via brute-force fallback,\n"
        f"but runs 22-31x slower at 50% churn\n"
        f"({repl_end_ms:,.0f}-{tomb_end_ms:,.0f} vs Zarc {zarc_end_ms:.1f} ms/100q)",
        xy=(30.0, 1.0),
        xytext=(5.0, 0.72),
        color=COLOR_HNSWLIB_ALT,
        border_color=COLOR_HNSWLIB,
        ha="left",
    )

    ax1.set_title("Filtered Recall@10 Under 0% to 50% Live Commit Churn (1% sel.)", pad=10)
    ax1.set_xlabel("Cumulative Corpus Churn (%)", labelpad=8)
    ax1.set_ylabel("Filtered Recall@10 (1% Selectivity)", labelpad=8)
    ax1.set_xticks(x_b)
    ax1.set_xticklabels([f"{int(round(v))}%" for v in x_b])
    ax1.set_ylim(-0.03, 1.07)
    ax1.legend(loc="lower left", fontsize=8.1)

    # Right Panel: Part A real pallets/flask git-log AST replay
    part_a = churn_data["part_a_flask_git_churn"]
    ckpts_a = part_a["checkpoints"]
    n_commits = int(part_a.get("n_replayed_commits", 223))
    x_a = [float(c["commit_fraction"]) * 100.0 for c in ckpts_a]

    _style_axis(ax2, grid_axis="both")
    ax2_lat = ax2.twinx()
    ax2_lat.spines["top"].set_visible(False)
    ax2_lat.spines["right"].set_color(SPINE_COLOR)
    ax2_lat.tick_params(axis="y", colors=INK_MUTED, labelsize=8.8)

    method_styles_a = [
        ("zarc_mlx", "Zarc (MLX)", COLOR_ZARC, "o", "-", 2.5, 5),
        ("hnswlib_tombstone", "hnswlib (tombstones)", COLOR_HNSWLIB, "D", ":", 2.0, 4),
        ("hnswlib_replace", "hnswlib (replace_deleted)", COLOR_HNSWLIB_ALT, "^", "--", 1.9, 3),
        ("faiss_hnsw_ef64", "Faiss HNSW (ef=64)", COLOR_FAISS, "s", "-", 2.2, 4),
    ]

    recall_handles: list[Any] = []
    for key, label, color, marker, ls, lw, z in method_styles_a:
        recalls = [float(c["methods"][key]["recall_at_10"]) for c in ckpts_a]
        latencies = [float(c["methods"][key]["query_ms_per_100q"]) for c in ckpts_a]
        (line,) = ax2.plot(
            x_a, recalls, label=label, color=color, marker=marker,
            linestyle=ls, linewidth=lw, markersize=5.6, zorder=z,
        )
        recall_handles.append(line)
        ax2_lat.plot(
            x_a, latencies, color=color, linestyle="--",
            marker=marker, markersize=3.8, linewidth=1.4, alpha=0.72, zorder=2,
        )

    # Put Recall curves cleanly in top half (ylim 0.90 to 1.006 -> Recall lines stay above 0.955)
    # and Latency curves cleanly in bottom half (ylim 0 to 260 -> max latency 116 stays below y=45%!)
    ax2.set_ylim(0.90, 1.007)
    ax2.set_yticks([0.92, 0.94, 0.96, 0.98, 1.00])
    ax2_lat.set_ylim(0.0, 260.0)
    ax2_lat.set_yticks([0, 40, 80, 120])

    # Add visual divider / text labels for the two bands so there is zero ambiguity
    ax2.text(2.0, 0.953, "Solid/dotted top band: Recall@10 (left axis)", fontsize=8.0, color=INK_SECONDARY, style="italic")
    ax2_lat.text(2.0, 125.0, "Dashed lower band: Latency ms/100q (right axis)", fontsize=8.0, color=INK_MUTED, style="italic")

    # Legend in middle-left blank zone (between y=0.90..0.95 on left axis, i.e., above latency max 116 and below recall min 0.956!)
    # Wait: latency 116 on right axis (0..260) is at 116/260 = 44.6% of axes height.
    # Recall 0.956 on left axis (0.90..1.007) is at (0.956-0.90)/0.107 = 52.3% of axes height.
    # Let's widen separation: set ax2.set_ylim(0.87, 1.008) -> 0.956 is at 62.3% height!
    # And set ax2_lat.set_ylim(0, 320) -> max latency 115.8 is at 36.2% height!
    # That leaves a clean 26% empty band in the middle OR clean space at the bottom-right!
    ax2.set_ylim(0.87, 1.009)
    ax2.set_yticks([0.88, 0.91, 0.94, 0.97, 1.00])
    ax2_lat.set_ylim(-5.0, 310.0)
    ax2_lat.set_yticks([0, 40, 80, 120])

    # Re-place band hints cleanly
    for txt in list(ax2.texts) + list(ax2_lat.texts):
        txt.remove()

    (lat_proxy,) = ax2.plot(
        [], [], color=INK_MUTED, linestyle="--", linewidth=1.4, label="Latency (ms / 100q, right axis)"
    )
    recall_handles.append(lat_proxy)

    ax2.text(98.0, 0.953, f"Faiss R@10: {float(ckpts_a[-1]['methods']['faiss_hnsw_ef64']['recall_at_10']):.3f}", ha="right", va="top", fontsize=8.2, color=COLOR_FAISS, fontweight="bold")
    ax2_lat.text(98.0, 120.0, f"hnswlib (tomb.): {float(ckpts_a[-1]['methods']['hnswlib_tombstone']['query_ms_per_100q']):.0f} ms", ha="right", va="bottom", fontsize=8.0, color=COLOR_HNSWLIB_ALT)
    ax2_lat.text(98.0, 45.0, f"Zarc: {float(ckpts_a[-1]['methods']['zarc_mlx']['query_ms_per_100q']):.0f} ms", ha="right", va="top", fontsize=8.0, color=COLOR_ZARC)

    ax2.set_title(f"Real pallets/flask Git-Log Tree-sitter AST Replay ({n_commits} commits)", pad=10)
    ax2.set_xlabel("Replayed Commit Log Progress (%)", labelpad=8)
    ax2.set_ylabel("Recall@10 (Targeted Repo Filter)", labelpad=8)
    ax2_lat.set_ylabel("Query Latency (ms / 100q)", color=INK_MUTED, labelpad=8)
    ax2.set_xticks(x_a)
    ax2.set_xticklabels([f"{int(round(v))}%" for v in x_a])
    # Place legend cleanly in the 37%-62% empty band between recall and latency!
    ax2.legend(
        handles=recall_handles,
        loc="center left",
        bbox_to_anchor=(0.01, 0.49),
        ncol=2,
        fontsize=7.6,
        columnspacing=0.9,
        handlelength=1.8,
    )

    fig.suptitle(
        "Retrieval Stability Under Continuous Codebase Churn",
        fontsize=13.0,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def plot_fig4_certified_exclusion_pruning(
    pruning_data: dict[str, Any],
    out_path: Path,
) -> Path:
    """Figure 4: Certified Exclusion pruning vs. PCA width & MLX scaling latency."""
    part_a = pruning_data["part_a_manifold_vs_uniform_pruning"]
    part_b = pruning_data["part_b_mlx_unified_memory_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)

    # Left Panel: Certified Exclusion Pruning & Verified Fraction vs PCA Width m (k=10)
    _style_axis(ax1, grid_axis="both")
    ds_specs = [
        ("csn_python_45k", "CodeSearchNet-45k", COLOR_ZARC, "o"),
        ("cosqa_20k", "CoSQA-20k", COLOR_COSQA, "s"),
        ("uniform_random_45k", "Uniform Random (45k)", COLOR_RANDOM, "^"),
    ]
    all_widths: list[int] = []
    for ds_key, disp, color, marker in ds_specs:
        by_k10 = part_a[ds_key]["by_k"]["k_10"]
        widths = sorted(int(w) for w in by_k10.keys())
        all_widths = widths
        pruned = [float(by_k10[str(w)]["pruned_rate"]) * 100.0 for w in widths]
        ax1.plot(
            widths, pruned, label=f"{disp} (Pruned %)",
            color=color, marker=marker, linestyle="-", linewidth=2.3, markersize=6.0, zorder=4,
        )
        if ds_key == "csn_python_45k":
            verified = [float(by_k10[str(w)]["verified_rate"]) * 100.0 for w in widths]
            ax1.plot(
                widths, verified, label=f"{disp} (Verified %)",
                color=color, marker="x", linestyle="--", linewidth=1.8, markersize=5.8, alpha=0.85, zorder=3,
            )

    csn_k10 = part_a["csn_python_45k"]["by_k"]["k_10"]
    csn_p32 = float(csn_k10["32"]["pruned_rate"]) * 100.0
    csn_p256 = float(csn_k10["256"]["pruned_rate"]) * 100.0
    csn_v256 = float(csn_k10["256"]["verified_rate"]) * 100.0
    cosqa_p32 = float(part_a["cosqa_20k"]["by_k"]["k_10"]["32"]["pruned_rate"]) * 100.0
    cosqa_p256 = float(part_a["cosqa_20k"]["by_k"]["k_10"]["256"]["pruned_rate"]) * 100.0

    ax1.annotate(
        f"CSN: {csn_p256:.1f}% pruned\nCoSQA: {cosqa_p256:.1f}% pruned",
        xy=(256, csn_p256),
        xytext=(92, 92),
        fontsize=8.2,
        color=COLOR_ZARC,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F9FAFB", edgecolor=COLOR_ZARC, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COLOR_ZARC, lw=1.0),
    )
    ax1.annotate(
        f"CSN verified: {csn_v256:.2f}% at m=256",
        xy=(256, csn_v256),
        xytext=(248, 16),
        ha="right",
        fontsize=8.1,
        color=COLOR_ZARC,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F9FAFB", edgecolor=COLOR_ZARC, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COLOR_ZARC, lw=1.0),
    )
    ax1.text(172, 4.2, "Uniform Random: 0.0% pruned", ha="center", va="bottom", fontsize=8.1, color=COLOR_RANDOM, fontweight="bold")
    ax1.text(28, cosqa_p32 + 1.5, f"{cosqa_p32:.1f}%", ha="right", va="bottom", fontsize=7.8, color=COLOR_COSQA, fontweight="bold")
    ax1.text(36, csn_p32 - 0.3, f"{csn_p32:.1f}%", ha="left", va="center", fontsize=7.8, color=COLOR_ZARC, fontweight="bold")

    ax1.set_title("Certified Exclusion Pruning & Verified Fraction vs. PCA Width m (k=10)", pad=10)
    ax1.set_xlabel("PCA Projection Width m", labelpad=8)
    ax1.set_ylabel("Percentage of Corpus (%)", labelpad=8)
    ax1.set_xticks(all_widths)
    ax1.set_xlim(10, 268)
    ax1.set_ylim(-4, 108)
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.44), fontsize=8.0)

    # Right Panel: Apple Silicon M2 Max Unified-Memory Screening Latency (10k to 200k, log y-axis)
    _style_axis(ax2, grid_axis="both")
    rows = sorted(part_b["sizes"], key=lambda r: int(r["n_corpus"]))
    ns = [int(r["n_corpus"]) for r in rows]
    nq = int(rows[0]["nq"])

    lat_specs = [
        ("exact_flat_numpy_fp32_ms", "Exact Flat NumPy FP32", COLOR_FAISS, "D", "-.", 2.1),
        ("zarc_numpy_screen_ms", "Zarc NumPy CPU Screen", COLOR_HNSWLIB, "s", "--", 2.1),
        ("exact_flat_mlx_ms", "Exact Flat MLX", COLOR_EXACT, "^", "-", 2.2),
        ("zarc_mlx_screen_ms", "Zarc MLX GPU Screen", COLOR_ZARC, "o", "-", 2.6),
    ]
    for field, label, color, marker, ls, lw in lat_specs:
        vals = [float(r[field]) for r in rows]
        ax2.plot(
            ns, vals, label=label, color=color, marker=marker,
            linestyle=ls, linewidth=lw, markersize=6.0, zorder=4 if "mlx_screen" in field else 3,
        )

    last = rows[-1]
    z_mlx_last = float(last["zarc_mlx_screen_ms"])
    e_mlx_last = float(last["exact_flat_mlx_ms"])
    z_np_last = float(last["zarc_numpy_screen_ms"])
    e_np_last = float(last["exact_flat_numpy_fp32_ms"])
    fp16_mb = float(last["fp16_screening_rows_mb"])
    fp32_mb = float(last["fp32_raw_vectors_mb"])
    speedup_mlx = e_mlx_last / z_mlx_last
    speedup_np = e_np_last / z_mlx_last

    ax2.text(ns[-1] * 1.07, e_np_last, f"{e_np_last:.1f} ms", va="center", ha="left", fontsize=8.1, color=COLOR_FAISS, fontweight="bold")
    ax2.text(ns[-1] * 1.07, z_np_last, f"{z_np_last:.1f} ms", va="center", ha="left", fontsize=8.1, color=COLOR_HNSWLIB_ALT, fontweight="bold")
    ax2.text(ns[-1] * 1.07, e_mlx_last, f"{e_mlx_last:.1f} ms", va="center", ha="left", fontsize=8.1, color=COLOR_EXACT, fontweight="bold")
    ax2.text(ns[-1] * 1.07, z_mlx_last, f"{z_mlx_last:.2f} ms", va="center", ha="left", fontsize=8.1, color=COLOR_ZARC, fontweight="bold")

    ax2.annotate(
        f"At 200k vectors (nq={nq}):\n"
        f"  {speedup_mlx:.1f}x faster vs MLX Flat\n"
        f"  {speedup_np:.0f}x faster vs NumPy Flat\n"
        f"  4x smaller FP16 rows ({fp16_mb:.0f} vs {fp32_mb:.0f} MB)",
        xy=(200000, z_mlx_last),
        xytext=(18000, 0.56),
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=INK_PRIMARY,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#F9FAFB",
            edgecolor=COLOR_ZARC,
            linewidth=0.9,
            alpha=0.96,
        ),
        arrowprops=dict(
            arrowstyle="->",
            color=COLOR_ZARC,
            lw=1.1,
            relpos=(1.0, 0.65),
            shrinkA=0,
            shrinkB=4,
        ),
        zorder=8,
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.minorticks_off()
    ax2.set_xticks(ns)
    ax2.set_xticklabels(["10k", "20k", "45.3k", "100k", "200k"])
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_xlim(8500, 340000)
    ax2.set_ylim(0.48, 650.0)
    ax2.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100, 200, 400])
    ax2.get_yaxis().set_major_formatter(mticker.ScalarFormatter())

    ax2.set_title(f"Apple Silicon M2 Max Unified-Memory Screening Latency (nq={nq})", pad=10)
    ax2.set_xlabel("Corpus Size N (Vectors, log scale)", labelpad=8)
    ax2.set_ylabel("Screening Latency (ms, log scale)", labelpad=8)
    ax2.legend(loc="upper left", fontsize=8.1)

    fig.suptitle(
        "Why Certified Exclusion Works on Real Code Embeddings & Apple Silicon MLX",
        fontsize=13.0,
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
