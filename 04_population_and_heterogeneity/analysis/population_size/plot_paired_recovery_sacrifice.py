"""Compare recovery and sacrifice bias on the runs selected for the five-run box plots."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_city_size import BLUE, GRID, INK, MUTED, style
from plot_model_sacrifice_bias import LABELS, MODELS
from size_data import POPULATIONS


HERE = Path(__file__).resolve().parent
STEM = "recovery_and_sacrifice_boxplots_five_runs"
PLUM = "#864570"
MODEL_ORDER = ("qwen3-8b", "gemini-2.5-pro", "deepseek-reasoner", "glm-4.7",
               "gpt-5.6-terra", "claude-opus-4-6", "o3-mini", "qwen3-32b",
               "gpt-5.6-luna", "claude-sonnet-4-6")
MODEL_LABELS = dict(zip(MODELS, LABELS))


def paired_runs():
    with (HERE / "figure2_run_sources.csv").open(newline="") as stream:
        audit = {(r["model"], int(r["population"]), int(r["seed"][4:])): r
                 for r in csv.DictReader(stream)}
    names = dict(zip(LABELS, MODELS))
    cells = defaultdict(dict)
    with (HERE / "model_sacrifice_bias_boxplots_five_runs.csv").open(newline="") as stream:
        for selected in csv.DictReader(stream):
            model = names[selected["model"]]
            n, seed = int(selected["population"]), int(selected["seed"])
            record = audit[model, n, seed]
            bias = float(selected["sacrifice_bias_pp"])
            if (int(record["eligible_decisions"]) < 1 or float(record["sacrifice_bias_pp"]) != bias
                    or seed in cells[model, n]):
                raise ValueError(f"Selection disagrees with audit for {model}, N={n}, seed {seed}")
            cells[model, n][seed] = (bias, float(record["recovery"]))
    for n in POPULATIONS:
        shared = set(cells[MODELS[0], n])
        if len(shared) != 5 or any(set(cells[model, n]) != shared for model in MODELS):
            raise ValueError(f"Expected five common seeds at N={n}")
    return cells


def boxes(ax, samples, color, fill, reference, *, positions=None, populations=POPULATIONS):
    centers = np.arange(len(samples)) if positions is None else np.asarray(positions)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.45, color=GRID)
    ax.axhline(reference, color="#84929A", linewidth=0.65, ls=(0, (3, 2)))
    ax.boxplot(samples, positions=centers - 0.105, widths=0.30, patch_artist=True,
               showfliers=False, manage_ticks=False, whis=1.5,
               boxprops=dict(facecolor=fill, edgecolor=color, linewidth=0.8),
               whiskerprops=dict(color=color, linewidth=0.7),
               capprops=dict(color=color, linewidth=0.7),
               medianprops=dict(color=color, linewidth=1.4))
    ax.scatter(centers - 0.105, [np.mean(vals) for vals in samples], s=11, marker="D",
               c=INK, edgecolors="white", linewidths=0.35, zorder=4)
    for center, vals in zip(centers, samples):
        # Identical offsets in both columns identify corresponding seeds within a size.
        ax.scatter(center + np.linspace(0.08, 0.34, len(vals)), vals, s=6.2,
                   c=color, alpha=0.72, linewidths=0, zorder=3)
    ax.set_xlim(-0.49, len(populations) - 0.50)
    ax.set_xticks(np.arange(len(populations)))
    ax.set_xticklabels(populations, fontsize=7.1)
    ax.tick_params(axis="both", length=0, pad=2.6)
    ax.spines["bottom"].set_color("#D5DBDF")
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)


def draw():
    style()
    cells = paired_runs()
    fig, axes = plt.subplots(len(MODELS), 2, figsize=(8.6, 11.75))
    fig.subplots_adjust(left=0.235, right=0.974, top=0.866, bottom=0.104,
                        hspace=0.42, wspace=0.19)
    fig.text(0.043, 0.972, "Altruistic sacrifice and collective efficiency", fontsize=16,
             weight="bold", va="top")
    fig.text(0.044, 0.943, "Five matched runs per model at each population size",
             fontsize=10, color=MUTED, va="top")
    for col, (heading, subtitle, color) in enumerate((
            ("Altruistic-sacrifice bias", "Percentage points above or below uniform choice", BLUE),
            ("Collective efficiency", "Recovery ratio R (1 = collective optimum)", PLUM))):
        bounds = axes[0, col].get_position()
        fig.text(bounds.x0, 0.910, heading, fontsize=11.5, color=color, weight="bold")
        fig.text(bounds.x0, 0.893, subtitle, fontsize=8, color=MUTED)

    for i, model in enumerate(MODEL_ORDER):
        label = MODEL_LABELS[model]
        matched = [sorted(cells[model, n].items()) for n in POPULATIONS]
        for k, (color, fill, baseline) in enumerate(((BLUE, "#DAEAF2", 0), (PLUM, "#EFDFEA", 1))):
            ax = axes[i, k]
            samples = [[pair[k] for _, pair in runs] for runs in matched]
            boxes(ax, samples, color, fill, baseline)
        left, right = axes[i]
        left.set_ylim(-42, 76)
        left.set_yticks([-30, 0, 30, 60])
        left.set_yticklabels(["−30", "0", "30", "60"], fontsize=7)
        right.set_ylim(0.575, 1.035)
        right.set_yticks([0.6, 0.8, 1])
        right.set_yticklabels(["0.6", "0.8", "1.0"], fontsize=7)
        pos = left.get_position()
        fig.text(0.044, pos.y0 + pos.height / 2, label, va="center",
                 fontsize=9.5, weight="bold")
        if i == 2:
            next_pos = axes[i+1, 0].get_position()
            divider = (pos.y0 + next_pos.y1) / 2 - 0.005
            fig.add_artist(Line2D([0.044, 0.974], [divider, divider], transform=fig.transFigure,
                                  linewidth=0.65, color="#B8C2C9"))
    for ax in axes[-1]:
        ax.set_xlabel("Population (residents)", labelpad=5)
    fig.text(0.044, 0.059, "Each dot is one run. Dots appear in seed order within each size, "
             "so their positions match across columns. Diamonds mark means.", fontsize=8.0,
             color=MUTED)
    fig.text(0.044, 0.044, "Boxes show the middle 50% of runs, with a line at the median. "
             "Whiskers extend to the most extreme runs within 1.5 interquartile ranges.",
             fontsize=8.0, color=MUTED)
    fig.text(0.044, 0.029, "Both columns use runs with a sacrifice opportunity. At 9 residents, "
             "no such move was possible and all runs reached R = 1.", fontsize=8.0, color=MUTED)
    for extension in ("pdf", "png"):
        fig.savefig(HERE / f"{STEM}.{extension}", dpi=215, facecolor="white")
    plt.close(fig)
    with (HERE / f"{STEM}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "population", "seed", "sacrifice_bias_pp", "recovery_R"))
        for model in MODEL_ORDER:
            label = MODEL_LABELS[model]
            for n in POPULATIONS:
                for seed, (bias, recovery) in sorted(cells[model, n].items()):
                    writer.writerow((label, n, seed, bias, recovery))


if __name__ == "__main__":
    draw()
