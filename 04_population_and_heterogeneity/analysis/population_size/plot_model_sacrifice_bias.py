"""Plot mean sacrifice bias and between-run SD for each model and population."""

import csv
from pathlib import Path
from statistics import stdev, variance

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

from plot_city_size import INK, MUTED, style
from size_data import NEGATIVE, POPULATIONS, POSITIVE, load_compact


HERE = Path(__file__).resolve().parent
MODELS = POSITIVE + NEGATIVE
LABELS = ("Qwen3-8B", "Gemini-2.5-Pro", "DeepSeek-Reasoner", "GPT-5.6-Terra",
          "GLM-4.7", "Claude-Opus-4.6", "o3-mini", "Qwen3-32B", "GPT-5.6-Luna",
          "Claude-Sonnet-4.6")


def draw():
    style()
    sizes = load_compact()
    # With two spaces per block at N=9, a move cannot lower the resident's
    # utility while increasing total utility. Its bias has no denominator.
    populations = (9,) + POPULATIONS
    values = np.full((len(MODELS), len(populations)), np.nan)
    deviations = np.full_like(values, np.nan)
    summaries = []
    for label in LABELS:
        summaries.append((label, 9, 0, None, None, None))
    for col, population in enumerate(POPULATIONS, start=1):
        data = sizes[population]
        for row, model in enumerate(MODELS):
            group = data.positive if model in POSITIVE else data.negative
            values[row, col] = group.sacrifice_bias.model_means[model]
            runs = group.sacrifice_bias_by_run[model]
            deviations[row, col] = stdev(runs)
            summaries.append((LABELS[row], population, len(runs), values[row, col],
                              deviations[row, col], variance(runs)))

    palette = LinearSegmentedColormap.from_list(
        "sacrifice", ["#93501e", "#e6ba90", "#faf9f6", "#98c5d7", "#176184"])
    palette.set_bad("#e8ebed")
    limit = 5 * np.ceil(np.nanmax(np.abs(values)) / 5)
    norm = Normalize(-limit, limit)
    fig = plt.figure(figsize=(6.65, 6.3), facecolor="white")
    fig.text(0.03, 0.965, "Bias toward altruistic sacrifice", fontsize=13, weight="bold",
             va="top")
    fig.text(0.03, 0.914, "Mean bias ± one standard deviation across runs (percentage points)",
             fontsize=9.1, color=MUTED, va="top")
    ax = fig.add_axes([0.241, 0.245, 0.728, 0.624])
    columns = np.arange(len(populations) + 1) - 0.5
    rows = np.arange(len(MODELS) + 1) - 0.5
    tiles = ax.pcolormesh(columns, rows, np.ma.masked_invalid(values), cmap=palette,
                          norm=norm, shading="flat")
    ax.set_ylim(rows[-1], rows[0])
    ax.set_xticks(range(len(populations)))
    ax.set_xticklabels(populations, fontsize=9.2, color=INK)
    ax.set_xlabel("Population (residents)", fontsize=9.5, labelpad=5)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(LABELS, fontsize=9.2, color=INK)
    ax.tick_params(axis="both", length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.vlines(np.arange(0.5, len(populations) - 1), -0.5, len(MODELS) - 0.5,
              color="white", linewidth=1.1)
    ax.hlines(np.arange(0.5, len(MODELS) - 1), -0.5, len(populations) - 0.5,
              color="white", linewidth=1.1)
    ax.axhline(len(POSITIVE) - 0.5, color="#45515a", linewidth=1.15)

    for (row, col), bias in np.ndenumerate(values):
        label = "—"
        color = MUTED
        if np.isfinite(bias):
            label = f"{bias:+.1f}".replace("-", "−")
            rgb = np.asarray(palette(norm(bias))[:3])
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4)
            luminance = linear @ [0.2126, 0.7152, 0.0722]
            color = "white" if luminance < 0.23 else "#15232c"
            ax.text(col, row - 0.15, label, color=color, fontsize=9.6, ha="center", va="center")
            ax.text(col, row + 0.21, f"± {deviations[row, col]:.1f}", color=color,
                    fontsize=7.8, ha="center", va="center")
            continue
        ax.text(col, row, label, color=color, fontsize=9.6, ha="center", va="center")

    scale = fig.add_axes([0.32, 0.125, 0.57, 0.015])
    bar = fig.colorbar(tiles, cax=scale, orientation="horizontal",
                       ticks=[-50, -25, 0, 25, 50])
    bar.set_ticklabels(["−50", "−25", "0", "+25", "+50"])
    bar.outline.set_visible(False)
    scale.tick_params(length=2.0, width=0.5, pad=2, labelsize=8)
    fig.text(0.03, 0.066, "Color shows mean bias relative to uniform choice. "
             "The top three models had positive mean bias in the main experiment.",
             fontsize=7.65, color=MUTED)
    fig.text(0.03, 0.045, "At 9 residents, no sacrifice was possible. At 18, "
             "11–13 of 20 runs per model offered an eligible choice.",
             fontsize=7.65, color=MUTED)
    fig.text(0.03, 0.024, "At larger sizes, all runs contributed (10 per size for Qwen3-8B, "
             "5 for each other model). Runs are weighted equally.",
             fontsize=7.65, color=MUTED)
    for extension in ("pdf", "png"):
        fig.savefig(HERE / f"model_sacrifice_bias_by_population.{extension}", dpi=240,
                    facecolor="white")
    plt.close(fig)
    with (HERE / "model_sacrifice_bias_by_population.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "population", "eligible_runs", "mean_bias_pp",
                         "sample_sd_pp", "sample_variance_pp_squared"))
        writer.writerows(summaries)


if __name__ == "__main__":
    draw()
