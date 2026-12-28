"""Figure S13. Compare model questionnaire scores with human boxplot summaries."""
import csv
from inspect import signature
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cbook import boxplot_stats
from human_boxplots import GROUPS, TRAITS, load_summary

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "yilin_release/questionnaire/outputs/questionnaire_repeated"
MODELS = ["gpt-5.6-luna", "gpt-5.6-terra", "o3-mini", "deepseek-reasoner",
          "glm-4.7", "qwen3-8b", "qwen3-32b", "gemini-2.5-pro",
          "claude-sonnet-4-6", "claude-opus-4-6"]
SELECTED = ["gpt-5.6-terra", "gpt-5.6-luna", "glm-4.7", "claude-sonnet-4-6",
            "qwen3-32b", "o3-mini", "claude-opus-4-6"]


DISPLAY = dict(zip(MODELS, ["GPT-5.6-Luna", "GPT-5.6-Terra", "o3-mini", "DeepSeek-Reasoner",
                            "GLM-4.7", "Qwen3-8B", "Qwen3-32B", "Gemini-2.5-Pro",
                            "Claude-Sonnet-4.6", "Claude-Opus-4.6"]))


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    scores = read_csv("model_scores.csv")
    human = load_summary()
    changes = {row["model"]: row for row in read_csv("selected_profile_changes.csv")}
    selected = [changes[model] for model in SELECTED]
    baseline = {name: [] for name in MODELS}
    for row in scores:
        if row["condition"] == "none":
            baseline[row["model"]].append(row)
    if any(len(rows) != 40 for rows in baseline.values()):
        raise ValueError("Expected 40 baseline questionnaires per model.")
    names = [f"{group} ({human[group]['n']})" for group in GROUPS] + [DISPLAY[m] for m in MODELS]
    fig = plt.figure(figsize=(11, 8))
    grid = fig.add_gridspec(2, 5, height_ratios=[1.5, 1], left=0.26, right=0.96,
                            top=0.91, bottom=0.12, hspace=0.45)
    fig.text(0.04, 0.955, "A   Humans and models without personality descriptions", weight="bold")
    for ix, trait in enumerate(TRAITS):
        ax = fig.add_subplot(grid[0, ix])
        boxes = [human[group]["boxes"][trait] for group in GROUPS]
        for name in MODELS:
            scores_for_trait = [float(row[trait]) for row in baseline[name]]
            boxes.append(boxplot_stats(scores_for_trait, whis=1.5)[0])
        direction = ({"orientation": "horizontal"} if "orientation" in signature(ax.bxp).parameters
                     else {"vert": False})
        ax.bxp(boxes, widths=0.65, showfliers=False, medianprops={"color": "black"}, **direction)
        ax.invert_yaxis()
        ax.set(xlim=(0.8, 6.2), xticks=[1, 3, 6], title=trait)
        ax.set_yticklabels(names if ix == 0 else [])
        ax.tick_params(labelsize=8)
    ax = fig.add_subplot(grid[1, :])
    arr = np.array([[float(row["delta_" + t]) for t in TRAITS] for row in selected])
    heatmap = ax.imshow(arr, aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
    colorbar = fig.colorbar(heatmap, ax=ax, ticks=[-1.5, 0, 1.5], fraction=0.04, pad=0.04)
    colorbar.set_label("Change from no profile (scale points)", fontsize=8)
    for (i, j), value in np.ndenumerate(arr):
        ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(TRAITS)))
    ax.set_xticklabels(TRAITS)
    ax.set_yticks(range(len(selected)))
    ax.set_yticklabels([f"{DISPLAY[name]} ({row['profile']}; {row['gameOptimalRuns']}/{row['gameTotalRuns']})"
                        for name, row in zip(SELECTED, selected)], fontsize=8)
    ax.set_title("B   Change in trait score from the no-description condition", loc="left")
    out = ROOT / "reproduced_figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "big_five_summary.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
