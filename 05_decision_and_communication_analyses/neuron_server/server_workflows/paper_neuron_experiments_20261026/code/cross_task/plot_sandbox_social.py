#!/usr/bin/env python3
"""Plot sandbox-style comparisons for schelling_support vs random_support.

Typography / layout aligned with emergence_of_altruism/scripts/plot_per_decision_density.py:
  title 16, axis labels 13, ticks/legend 11, light y-grid, outside legend, PNG+PDF.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Shared publication style (match density_per_decision figure)
TITLE_FS = 16
AXIS_FS = 13
TICK_FS = 11
LEGEND_FS = 11
GRID_ALPHA = 0.20
REF_COLOR = "#5c6b7a"
RANDOM_COLOR = "#2b6cb0"
RANDOM_FACE = "#7fb3d5"
RANDOM_DOT = "#8fa6c6"
ALTRUISM_COLOR = "#c0392b"  # same red family as message-board marker
PAD_INCHES = 0.15


def save_figure(fig: plt.Figure, out_path: str, dpi: int = 300) -> None:
    """Save PNG and a matching PDF next to it."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=PAD_INCHES)
    pdf_path = out.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=PAD_INCHES)
    print(f"Saved {out}")
    print(f"Saved {pdf_path}")


def style_axes(ax: plt.Axes) -> None:
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, axis="y", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("0.15")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot sandbox-style comparisons for schelling_support vs random_support."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="nature/results_token_lr_social_200_10_1e-5.csv",
        help="Input CSV file path (relative to repo root).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=".",
        help="Output directory for generated figures.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Optional prefix for output filenames (e.g. 'exp1_').",
    )
    parser.add_argument(
        "--only-panel",
        action="store_true",
        help="Only generate the multi-metric panel figure (sandbox_D_metrics_panel).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Output path for the metrics panel PNG (overrides --outdir/--prefix).",
    )
    args = parser.parse_args()

    sns.set_theme(style="whitegrid")
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": TICK_FS,
            "axes.titlesize": TITLE_FS,
            "axes.labelsize": AXIS_FS,
            "xtick.labelsize": TICK_FS,
            "ytick.labelsize": TICK_FS,
            "legend.fontsize": LEGEND_FS,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )

    os.makedirs(args.outdir, exist_ok=True)

    csv_path = args.csv
    df = pd.read_csv(csv_path)

    # Only compare schelling_support vs random_support (no `full`)
    df = df[df["model_type"].isin(["schelling_support", "random_support"])].copy()
    if len(df) == 0:
        raise ValueError("No rows found for model_type in {schelling_support, random_support}.")

    df_random = df[df["model_type"] == "random_support"].copy()
    df_schelling = df[df["model_type"] == "schelling_support"].copy()
    if len(df_schelling) == 0:
        raise ValueError("No schelling_support rows found in CSV.")

    # --------------------
    # 1D sandbox plot:
    # - Random support: boxplot + jittered points
    # - Schelling support: a single red dot
    # --------------------
    def sandbox_1d(metric: str, y_label: str, baseline_y: Optional[float], out_png: str) -> None:
        y_random = df_random[metric].dropna().astype(float)
        y_schelling = df_schelling[metric].dropna().astype(float)
        y_s = float(y_schelling.iloc[0]) if len(y_schelling) > 0 else float("nan")

        fig, ax = plt.subplots(figsize=(6.5, 4.2))

        x_random = 0.0
        x_schelling = 1.0

        if len(y_random) > 0:
            ax.boxplot(
                y_random.values,
                positions=[x_random],
                widths=0.35,
                showfliers=False,
                patch_artist=True,
                boxprops=dict(
                    facecolor=RANDOM_FACE, alpha=0.35, edgecolor=RANDOM_COLOR, linewidth=1.2
                ),
                medianprops=dict(color=RANDOM_COLOR, linewidth=2.0),
                whiskerprops=dict(color=RANDOM_COLOR, linewidth=1.2),
                capprops=dict(color=RANDOM_COLOR, linewidth=1.2),
            )

            rng = np.random.default_rng(0)
            x_j = x_random + rng.normal(0, 0.035, size=len(y_random))
            y_scale = float(np.nanstd(y_random.values)) if len(y_random) > 1 else 1.0
            y_jitter = 0.015 * y_scale
            y_j = y_random.values + rng.normal(0, y_jitter, size=len(y_random))
            ax.scatter(x_j, y_j, s=16, alpha=0.35, color=RANDOM_COLOR, edgecolors="none")

        if not np.isnan(y_s):
            ax.scatter(
                [x_schelling],
                [y_s],
                s=90,
                color=ALTRUISM_COLOR,
                edgecolors="white",
                linewidths=1.0,
                zorder=5,
            )

        if baseline_y is not None and not np.isnan(baseline_y):
            ax.axhline(baseline_y, color=REF_COLOR, linestyle="--", linewidth=1.15, alpha=0.9)

        ax.set_xticks([x_random, x_schelling])
        ax.set_xticklabels(["Random support", "Schelling support"])
        ax.set_ylabel(y_label, fontsize=AXIS_FS)
        ax.set_xlabel("")
        style_axes(ax)
        fig.suptitle(f"Sandbox: {y_label}", fontsize=TITLE_FS, y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        save_figure(fig, out_png)
        plt.close(fig)

    if not args.only_panel:
        sandbox_1d(
            metric="r2",
            y_label="R²",
            baseline_y=0.0,
            out_png=os.path.join(args.outdir, f"{args.prefix}sandbox_A_r2_distribution.png"),
        )

        sandbox_1d(
            metric="pearson",
            y_label="Pearson correlation",
            baseline_y=0.0,
            out_png=os.path.join(args.outdir, f"{args.prefix}sandbox_B_pearson_distribution.png"),
        )

        # --------------------
        # 3. MSE vs R² scatter sandbox
        # --------------------
        fig, ax = plt.subplots(figsize=(6.5, 4.2))

        xr = df_random["r2"].astype(float).values
        yr = df_random["mse"].astype(float).values
        rng = np.random.default_rng(0)

        x_std = float(np.nanstd(xr)) if len(xr) > 1 else 0.01
        y_std = float(np.nanstd(yr)) if len(yr) > 1 else 0.001
        x_jitter_scale = max(0.003, 0.01 * x_std)
        y_jitter_scale = max(0.0005, 0.01 * y_std)
        xj = xr + rng.normal(0, x_jitter_scale, size=len(xr))
        yj = yr + rng.normal(0, y_jitter_scale, size=len(yr))

        ax.scatter(
            xj,
            yj,
            s=18,
            alpha=0.35,
            color=RANDOM_COLOR,
            edgecolors="none",
            label="Random",
        )

        xs = float(df_schelling["r2"].iloc[0])
        ys = float(df_schelling["mse"].iloc[0])
        ax.scatter(
            [xs],
            [ys],
            s=120,
            color=ALTRUISM_COLOR,
            edgecolors="white",
            linewidths=1.2,
            zorder=10,
            label="Altruism",
        )

        ax.axvline(0.0, color=REF_COLOR, linestyle="--", linewidth=1.15, alpha=0.9)
        ax.set_xlabel("R²", fontsize=AXIS_FS)
        ax.set_ylabel("MSE", fontsize=AXIS_FS)
        style_axes(ax)
        fig.suptitle("Sandbox: MSE vs R²", fontsize=TITLE_FS, y=0.98)
        fig.legend(
            loc="lower right",
            bbox_to_anchor=(0.98, 0.88),
            ncol=2,
            fontsize=LEGEND_FS,
            frameon=False,
            handlelength=1.6,
            columnspacing=1.2,
            borderaxespad=0.0,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        save_figure(fig, os.path.join(args.outdir, f"{args.prefix}sandbox_C_mse_vs_r2.png"))
        plt.close(fig)

    # --------------------
    # 4. Multi-metric panel
    # --------------------
    metrics: List[Tuple[str, str]] = [
        ("r2", r"$R^2 \uparrow$"),
        ("pearson", r"$Pearson\ r \uparrow$"),
        ("mse", r"$MSE \downarrow$"),
        ("mae", r"$MAE \downarrow$"),
        ("explained_var", r"$Explained\ Variance \uparrow$"),
    ]

    metrics = [(m, label) for (m, label) in metrics if m in df.columns]
    n_rows = len(metrics)
    if n_rows > 0:
        fig, axes = plt.subplots(
            n_rows,
            1,
            figsize=(7.5, 1.55 * n_rows),
            sharex=False,
        )
        fig.patch.set_facecolor("white")
        if n_rows == 1:
            axes = [axes]

        rng_panel = np.random.default_rng(1)

        for ax, (metric, label) in zip(axes, metrics):
            ax.set_facecolor("white")
            vals_random = df_random[metric].astype(float)
            vals_random = vals_random[~np.isnan(vals_random)]
            if len(vals_random) == 0:
                continue

            y_center = 0.0
            y_j = y_center + rng_panel.normal(0, 0.08, size=len(vals_random))

            ax.scatter(
                vals_random,
                y_j,
                s=12,
                alpha=0.42,
                color=RANDOM_DOT,
                edgecolors="none",
            )

            s_vals = df_schelling[metric].astype(float)
            s_vals = s_vals[~np.isnan(s_vals)]
            if len(s_vals) > 0:
                s_val = float(s_vals.iloc[0])
                ax.axvline(
                    s_val,
                    color=ALTRUISM_COLOR,
                    linestyle="--",
                    linewidth=1.6,
                )
                ax.scatter(
                    [s_val],
                    [y_center],
                    s=60,
                    marker="D",
                    color=ALTRUISM_COLOR,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=5,
                    label="Altruism",
                )

            ax.set_yticks([y_center])
            ax.set_yticklabels([label], fontsize=TICK_FS)
            ax.set_ylim(-0.4, 0.4)
            ax.tick_params(labelsize=TICK_FS)
            ax.grid(True, axis="y", linestyle=":", alpha=GRID_ALPHA)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
                spine.set_color("0.15")

        dot_handle = plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            color=RANDOM_DOT,
            markersize=6,
            alpha=0.9,
            label="Random subsets",
        )
        line_handle = plt.Line2D(
            [],
            [],
            linestyle="--",
            color=ALTRUISM_COLOR,
            linewidth=1.6,
            marker="D",
            markersize=6,
            markerfacecolor=ALTRUISM_COLOR,
            markeredgecolor="white",
            label="Identified neurons",
        )
        fig.legend(
            handles=[dot_handle, line_handle],
            labels=["Random subsets", "Identified neurons"],
            loc="lower right",
            bbox_to_anchor=(0.98, 0.855),
            ncol=2,
            fontsize=LEGEND_FS,
            frameon=False,
            handlelength=1.6,
            columnspacing=1.2,
            borderaxespad=0.0,
        )

        axes[-1].set_xlabel("Metric value", fontsize=AXIS_FS)
        fig.suptitle(
            "Cross-task transfer performance:\n"
            "altruism-associated neurons vs. matched random subsets",
            y=0.97,
            fontsize=TITLE_FS,
        )
        fig.subplots_adjust(top=0.84, bottom=0.10, left=0.14, right=0.98, hspace=0.35)
        panel_out = args.out or os.path.join(
            args.outdir, f"{args.prefix}sandbox_D_metrics_panel.png"
        )
        save_figure(fig, panel_out)
        plt.close(fig)

    n_random_total = len(df_random)
    n_random_pearson_nan = int(df_random["pearson"].isna().sum())
    n_random_r2_le_0 = int((df_random["r2"] <= 0).sum())
    print(
        f"Random support: total={n_random_total}, "
        f"pearson_nan={n_random_pearson_nan}, r2<=0={n_random_r2_le_0}"
    )
    print(
        f"Schelling support: total={len(df_schelling)}, "
        f"pearson_nan={int(df_schelling['pearson'].isna().sum())}, "
        f"r2<=0={int((df_schelling['r2'] <= 0).sum())}"
    )


if __name__ == "__main__":
    main()
