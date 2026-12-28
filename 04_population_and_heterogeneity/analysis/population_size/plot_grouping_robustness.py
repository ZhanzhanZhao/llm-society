"""Compare four- and five-model groupings with the primary three-model comparison."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_city_size import BLUE, INK, MUTED, POPULATIONS as ELIGIBLE_SIZES, PROJECT, style
from plot_five_model_group_gaps import group_differences
from plot_paired_recovery_sacrifice import MODEL_ORDER, PLUM, boxes
from size_data import load_compact


HERE = Path(__file__).resolve().parent
POPULATIONS = (9, *ELIGIBLE_SIZES)


def draw(summary_dir=None):
    PROJECT.mkdir(exist_ok=True, parents=True)
    style()
    nine_sources = list(csv.DictReader((HERE / "figure2_nine_resident_run_sources.csv").open()))
    if len(nine_sources) != 50 or any(float(r["recovery_R"]) != 1 for r in nine_sources):
        raise ValueError("The selected nine-resident runs must all have recovery one.")
    differences = {}
    summary = []
    for group_size in (3, 4, 5):
        gaps, _, records = group_differences(group_size)
        gaps[9] = np.column_stack((np.full(5, np.nan), np.zeros(5)))
        differences[group_size] = gaps
        summary.append({
            "population": 9, "altruistic_group_models": group_size,
            "remaining_group_models": 10-group_size, "matched_seeds": 5,
            "sacrifice_bias_gap_mean_pp": None, "sacrifice_bias_gap_sd_pp": None,
            "recovery_gap_mean_R": 0, "recovery_gap_sd_R": 0,
        })
        summary.extend(record for record in records if record["population"] in POPULATIONS)

    # Use every available run to summarize consistency across the same
    # nine-block conditions. These estimates are separate from the plotted
    # five-run subsets used for the membership sensitivity comparisons.
    full_data = load_compact(populations=ELIGIBLE_SIZES)
    condition_records = []
    consistency = []
    for model in MODEL_ORDER:
        positive = 0
        for n, item in full_data.items():
            means = {**item.positive.sacrifice_bias.model_means,
                     **item.negative.sacrifice_bias.model_means}
            bias = means[model]
            positive += bias > 0
            condition_records.append({"model": model, "population": n,
                                      "mean_sacrifice_bias_pp": bias, "positive_mean": bias > 0})
        consistency.append({"model": model, "positive_populations": positive,
                            "eligible_populations": len(full_data),
                            "positive_fraction": positive/len(full_data)})

    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.5))
    fig.subplots_adjust(left=0.105, right=0.980, bottom=0.155, top=0.815,
                        hspace=0.65, wspace=0.28)
    fig.text(0.035, 0.968, "Sensitivity to model-group membership", fontsize=13.2,
             weight="bold", va="top")
    fig.text(0.036, 0.918, "Five runs per model and population. Group minus remaining models.",
             fontsize=8.5, color=MUTED, va="top")
    fig.legend(handles=[
        Line2D([], [], linestyle="none", marker="o", markersize=2.8, color=MUTED,
               label="Gap within a seed"),
        Line2D([], [], linestyle="none", marker="D", markersize=3.2, color=INK, label="Mean"),
        Line2D([], [], color=BLUE, linewidth=1.3, label="Median"),
    ], loc="upper right", bbox_to_anchor=(0.985, 0.924), ncol=3,
        fontsize=6.7, frameon=False, handlelength=1.3, handletextpad=0.4,
        columnspacing=1.0)

    for metric in (0, 1):
        comparable_values = [x for size in (4, 5) for n in POPULATIONS if n != 9
                             for x in differences[size][n][:, metric]]
        low, high = min(0, min(comparable_values)), max(comparable_values)
        margin = (high-low)*0.10
        for row, group_size in enumerate((4, 5)):
            ax = axes[row, metric]
            positions = list(range(1 if metric == 0 else 0, len(POPULATIONS)))
            samples = [differences[group_size][POPULATIONS[j]][:, metric] for j in positions]
            color, fill = (BLUE, "#DAEAF2") if metric == 0 else (PLUM, "#EFDFEA")
            boxes(ax, samples, color, fill, 0, positions=positions, populations=POPULATIONS)
            ax.plot(np.asarray(positions)-0.105, np.mean(samples, axis=1),
                    color=color, linewidth=0.85, zorder=2)
            if metric == 0:
                ax.axvspan(-0.45, 0.45, facecolor="#F0F2F4", zorder=0)
                ax.text(0, 0.5, "—", transform=ax.get_xaxis_transform(),
                        va="center", ha="center", color=MUTED, fontsize=8)
            ax.set_ylim(low-margin, high+margin)
            letter = "ABCD"[row*2+metric]
            title = "Sacrifice-bias gap" if metric == 0 else "Efficiency gap"
            ax.set_title(f"{letter}  {group_size} vs {10-group_size} models — {title}",
                         fontsize=8.4, weight="bold", loc="left", pad=8, color=color)
            label = "Difference in bias (pp)" if metric == 0 else "Difference in recovery R"
            ax.set_ylabel(label, fontsize=7.2, labelpad=3)
            ax.set_xlabel("Population (residents)", fontsize=7.5, labelpad=4)
            ax.tick_params(axis="both", labelsize=7)
    fig.text(0.036, 0.066, "The four-model group adds GLM-4.7 to Qwen3-8B, Gemini-2.5-Pro, "
             "and DeepSeek-Reasoner.", fontsize=7.0, color=MUTED)
    fig.text(0.036, 0.043, "The five-model group also adds GPT-5.6-Terra. At nine residents, "
             "sacrifice bias is undefined and recovery gaps are zero.", fontsize=7.0, color=MUTED)
    fig.text(0.036, 0.020, "Boxes show quartiles and medians. Whiskers reach observations "
             "within 1.5 interquartile ranges, and diamonds mark means.",
             fontsize=7.0, color=MUTED)
    fig.savefig(PROJECT / "city_size_grouping_robustness.pdf", dpi=240, facecolor="white")
    plt.close(fig)
    if summary_dir is None:
        return
    with (summary_dir / "grouping_robustness_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for name, records in (("grouping_consistency_by_size", condition_records),
                          ("grouping_consistency_summary", consistency)):
        with (summary_dir / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    draw(PROJECT)
