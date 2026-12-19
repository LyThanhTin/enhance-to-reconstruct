"""Cross-experiment aggregation, summary tables, and analysis plots."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_summary_tables(
    df: pd.DataFrame,
    output_dir: Path | str,
    prefix: str = "summary",
) -> None:
    """Save experiment results as both CSV and formatted Markdown tables."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / f"{prefix}.csv"
    df.to_csv(csv_path, index=False)

    md_path = out / f"{prefix}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {prefix.replace('_', ' ').title()}\n\n")
        f.write(_dataframe_to_markdown(df))
        f.write("\n")


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as a GitHub-flavored Markdown table without extra deps."""
    if df.empty:
        return "_No results available._"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, float):
                cells.append("N/A" if np.isnan(val) else f"{val:.3f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_experiment_bars(
    df: pd.DataFrame,
    metrics: Sequence[str],
    output_path: Path | str,
    title: str = "Experiment Comparison",
    label_col: str = "method",
) -> Optional[Path]:
    """Plot side-by-side bar charts for selected metrics across preprocessing methods."""
    valid_metrics = [m for m in metrics if m in df.columns and not df[m].isna().all()]
    if df.empty or not valid_metrics:
        return None

    n = len(valid_metrics)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.0 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    labels = df[label_col].astype(str).tolist()
    x = np.arange(len(labels))
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(labels), 3)))

    for idx, metric in enumerate(valid_metrics):
        ax = axes_flat[idx]
        vals = df[metric].fillna(0.0).to_numpy(dtype=float)
        bars = ax.bar(x, vals, color=colors[: len(labels)], edgecolor="black", linewidth=0.6)
        ax.set_title(metric.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for idx in range(len(valid_metrics), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_clahe_heatmap(
    df: pd.DataFrame,
    metric: str,
    output_path: Path | str,
    title: Optional[str] = None,
) -> Optional[Path]:
    """Plot a 2D heatmap of CLAHE (clip_limit x tile_grid_size) for Experiment B.

    Expects either explicit `clip_limit` / `tile_grid` columns or method names
    matching `clahe_c<clip>_t<tile>` (e.g. `clahe_c2_t8`).
    """
    if df.empty or metric not in df.columns or df[metric].isna().all():
        return None

    work = df.copy()
    if "clip_limit" not in work.columns or "tile_grid" not in work.columns:
        clips: List[Optional[float]] = []
        tiles: List[Optional[int]] = []
        for name in work["method"].astype(str):
            m = re.search(r"c(\d+(?:\.\d+)?)_t(\d+)", name)
            if m:
                clips.append(float(m.group(1)))
                tiles.append(int(m.group(2)))
            else:
                clips.append(None)
                tiles.append(None)
        work["clip_limit"] = clips
        work["tile_grid"] = tiles

    work = work.dropna(subset=["clip_limit", "tile_grid", metric])
    if work.empty:
        return None

    pivot = work.pivot_table(
        index="clip_limit", columns="tile_grid", values=metric, aggfunc="mean"
    )

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    im = ax.imshow(pivot.to_numpy(dtype=float), cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels([f"{int(c)}x{int(c)}" for c in pivot.columns])
    ax.set_yticklabels([f"{r:g}" for r in pivot.index])
    ax.set_xlabel("Tile Grid Size")
    ax.set_ylabel("Clip Limit")
    ax.set_title(title or f"CLAHE Grid Search: {metric}")

    data = pivot.to_numpy(dtype=float)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isnan(data[i, j]):
                ax.text(
                    j, i, f"{data[i, j]:.2f}",
                    ha="center", va="center", color="white", fontweight="bold"
                )

    fig.colorbar(im, ax=ax, label=metric)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
