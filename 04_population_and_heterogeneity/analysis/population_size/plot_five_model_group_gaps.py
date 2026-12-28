"""Plot differences between two groups of models in the paired figure."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from plot_city_size import BLUE, GRID, INK, MUTED, style
from plot_paired_recovery_sacrifice import MODEL_LABELS, MODEL_ORDER, PLUM, paired_runs
from size_data import POPULATIONS


HERE = Path(__file__).resolve().parent
STEMS = {4: "four_model_group_gaps_five_runs", 5: "five_model_group_gaps_five_runs"}


def group_differences(group_size=5):
    cells = paired_runs()
    altruistic = MODEL_ORDER[:group_size]
    remaining = MODEL_ORDER[group_size:]
    seed_records = []
    summaries = []
    differences = {}
    for population in POPULATIONS:
        seed_gaps = []
        seeds = sorted(cells[MODEL_ORDER[0], population])
        for seed in seeds:
            first_mean = np.mean([cells[m, population][seed] for m in altruistic], axis=0)
            remaining_mean = np.mean([cells[m, population][seed] for m in remaining], axis=0)
            gap = first_mean - remaining_mean
            seed_gaps.append(gap)
            seed_records.append({
                "population": population, "seed": seed,
                "altruistic_group_bias_pp": first_mean[0],
                "remaining_group_bias_pp": remaining_mean[0],
                "sacrifice_bias_gap_pp": gap[0],
                "altruistic_group_recovery_R": first_mean[1],
                "remaining_group_recovery_R": remaining_mean[1],
                "recovery_gap_R": gap[1],
            })
        differences[population] = np.asarray(seed_gaps)
        average = np.mean(seed_gaps, axis=0)
        sd = np.std(seed_gaps, axis=0, ddof=1)
        summaries.append({
            "population": population, "altruistic_group_models": len(altruistic),
            "remaining_group_models": len(remaining),
            "matched_seeds": len(seeds), "sacrifice_bias_gap_mean_pp": average[0],
            "sacrifice_bias_gap_sd_pp": sd[0],
            "recovery_gap_mean_R": average[1], "recovery_gap_sd_R": sd[1],
        })
    return differences, seed_records, summaries


def draw(group_size=5):
    style()
    differences, seed_records, summaries = group_differences(group_size)
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 4.9))
    fig.subplots_adjust(left=0.088, right=0.976, top=0.72, bottom=0.31, wspace=0.27)
    fig.text(0.045, 0.96, "Collective efficiency and altruistic sacrifice gaps", fontsize=14,
             weight="bold", va="top")
    fig.text(0.045, 0.903, f"Altruistic group (first {group_size} models) minus the remaining "
             f"{len(MODEL_ORDER) - group_size}",
             fontsize=10, color=MUTED, va="top")
    handles = [
        Line2D([], [], linestyle="none", marker="o", color="#778591",
               markersize=3, label="Gap within a seed"),
        Line2D([], [], marker="D", color=INK, linewidth=1, markersize=4,
               label="Mean ± SD across five seeds"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.037, 0.863),
               fontsize=8, frameon=False, ncol=2, columnspacing=2.0, handlelength=2)
    positions = np.arange(len(POPULATIONS))
    specifications = (
        (1, PLUM, "A", "Collective efficiency gap", "Difference in recovery ratio $R$"),
        (0, BLUE, "B", "Altruistic-sacrifice bias gap", "Difference in bias (percentage points)"),
    )
    for ax, (metric, color, letter, title, label) in zip(axes, specifications):
        samples = [differences[n][:, metric] for n in POPULATIONS]
        average = np.mean(samples, axis=1)
        sd = np.std(samples, axis=1, ddof=1)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.axhline(0, color="#81909A", linewidth=0.85, linestyle=(0, (3, 2)))
        ax.plot(positions, average, color=color, linewidth=1.1, alpha=0.85)
        for x, values in zip(positions, samples):
            ax.scatter(x + np.linspace(-0.10, 0.10, len(values)), values, s=14,
                       color=color, alpha=0.36, edgecolors="none", zorder=3)
        ax.errorbar(positions, average, yerr=sd, fmt="D", markersize=4.5, color=color,
                    elinewidth=1.0, capsize=3, markeredgecolor="white",
                    markeredgewidth=0.5, zorder=4)
        ax.set_title(f"{letter}  {title}", fontsize=10, weight="bold", loc="left", pad=10)
        ax.set_ylabel(label, fontsize=9)
        ax.set_xlabel("Population (residents)", fontsize=9, labelpad=5)
        ax.set_xticks(positions)
        ax.set_xticklabels(POPULATIONS, fontsize=8.5)
        ax.set_xlim(-0.35, len(positions) - 0.65)
        ax.tick_params(length=2.8, width=0.55, pad=3, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylim(-0.025, 0.355)
    axes[0].set_yticks([0, 0.1, 0.2, 0.3])
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
    axes[1].set_ylim(-28, 49)
    axes[1].set_yticks([-20, 0, 20, 40])
    altruistic_names = [MODEL_LABELS[m] for m in MODEL_ORDER[:group_size]]
    remaining_names = [MODEL_LABELS[m] for m in MODEL_ORDER[group_size:]]
    fig.text(0.045, 0.188, "The altruistic group includes " + ", ".join(altruistic_names) + ".",
             fontsize=8.0, color=INK)
    fig.text(0.045, 0.155, "The remaining models are " + ", ".join(remaining_names) + ".",
             fontsize=8.0, color=INK)
    fig.text(0.045, 0.109, "Each gap uses equal-weight model means within the same seed. "
             "Bars show the sample SD of five seed-level gaps.", fontsize=7.7, color=MUTED)
    fig.text(0.045, 0.076, "Both measures use the same 250 runs as the paired box plots. "
             "All selected runs offered an opportunity for sacrifice.", fontsize=7.7, color=MUTED)
    fig.text(0.045, 0.043, "At 18 residents, seeds are 44, 45, 47, 51, 52. "
             "At larger sizes, seeds are 42–46. Positive gaps favor the first group.",
             fontsize=7.7, color=MUTED)
    for extension in ("pdf", "png"):
        fig.savefig(HERE / f"{STEMS[group_size]}.{extension}", dpi=240, facecolor="white")
    plt.close(fig)
    for suffix, records in (("seed_gaps", seed_records), ("summary", summaries)):
        with (HERE / f"{STEMS[group_size]}_{suffix}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    for record in summaries:
        print(f"N={record['population']}: recovery gap "
              f"{record['recovery_gap_mean_R']:.4f} ± {record['recovery_gap_sd_R']:.4f}; "
              f"sacrifice bias gap {record['sacrifice_bias_gap_mean_pp']:.2f} "
              f"± {record['sacrifice_bias_gap_sd_pp']:.2f} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-size", type=int, choices=(4, 5), default=5)
    draw(group_size=parser.parse_args().group_size)
