"""Publication figures from audited local questionnaire scores."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument("--partial", action="store_true")
parser.add_argument("--allow-incomplete", action="store_true")
args = parser.parse_args()
OUT = ROOT / ("work/repeated_preview" if args.partial else "outputs/questionnaire_repeated")
audit = json.loads((OUT / "audit.json").read_text())
if not args.partial and not args.allow_incomplete:
    assert audit["complete"] and audit["acceptedResponses"] == 1520
manifest = json.loads((ROOT / "outputs/questionnaire_conditions.json").read_text())
scores = pd.read_csv(OUT / "model_scores.csv")
humans = pd.read_csv(OUT / "human_scores_anonymized.csv")
deltas = pd.read_csv(OUT / "paired_deltas.csv")
chosen = json.loads((OUT / "game_selected_profiles.json").read_text())
traits = manifest["traits"]
models = manifest["models"]
intervention_models = ["gpt-5.6-terra", "gpt-5.6-luna", "glm-4.7", "claude-sonnet-4-6",
                       "qwen3-32b", "o3-mini", "claude-opus-4-6"]
names = {"gpt-5.6-luna": "GPT-5.6-Luna", "gpt-5.6-terra": "GPT-5.6-Terra",
         "o3-mini": "o3-mini", "deepseek-reasoner": "DeepSeek-Reasoner",
         "glm-4.7": "GLM-4.7", "qwen3-8b": "Qwen3-8B", "qwen3-32b": "Qwen3-32B",
         "gemini-2.5-pro": "Gemini-2.5-Pro", "claude-sonnet-4-6": "Claude-Sonnet-4.6",
         "claude-opus-4-6": "Claude-Opus-4.6"}
colors = {"Human: no board": "#6A737C", "Human: board": "#238B71", "none": "#3479A8",
          "neutral": "#B0B6BB", "somewhat": "#C49A28", "quite": "#6F63A8", "very": "#B44F7A"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                     "axes.labelsize": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#C1C7CD",
                     "xtick.color": "#48515A", "ytick.color": "#303840",
                     "text.color": "#20272D", "axes.labelcolor": "#303840",
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def boxes(ax, values, labels, palette, show_labels=True, score=True):
    positions = np.arange(len(values))
    bp = ax.boxplot(values, positions=positions, orientation="horizontal", widths=.56, patch_artist=True,
                    showfliers=True, whis=1.5,
                    medianprops={"color": "#20272D", "linewidth": 1.2},
                    flierprops={"marker": ".", "markersize": 2.5, "markeredgecolor": "#67727C", "alpha": .55},
                    whiskerprops={"color": "#7D8790", "linewidth": .8},
                    capprops={"color": "#7D8790", "linewidth": .8})
    for patch, color in zip(bp["boxes"], palette):
        patch.set(facecolor=color, alpha=.7, edgecolor=color, linewidth=.8)
    ax.set_yticks(positions, labels if show_labels else [""] * len(labels))
    ax.tick_params(axis="y", length=0, pad=6, labelsize=9)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E7EBEE", linewidth=.6)
    if score:
        ax.set_xlim(.8, 6.2)
        ax.set_xticks(range(1, 7))
    return bp


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=220)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)


fig, axes = plt.subplots(1, 5, figsize=(20, 7.4))
for k, (ax, trait) in enumerate(zip(axes, traits)):
    values = [humans.loc[humans.group == group, trait].values for group in ["Human: no board", "Human: board"]]
    values += [scores.loc[(scores.model == model) & (scores.condition == "none"), trait].values for model in models]
    labels = ["Human: no board (99)", "Human: board (98)"] + [
        f"{names[m]} ({len(scores[(scores.model == m) & (scores.condition == 'none')])})" for m in models]
    palette = [colors["Human: no board"], colors["Human: board"]] + [colors["none"]] * 10
    boxes(ax, values, labels, palette, show_labels=k == 0)
    ax.set_title(f"{'ABCDE'[k]}   {trait}", loc="left", pad=14)
    ax.set_xlabel("Score")
    ax.axhline(1.5, color="#CED5DA", linewidth=.8)
fig.suptitle("Big Five questionnaires: humans and ten model baselines", x=.14, y=.98,
             ha="left", fontsize=17, fontweight="bold")
fig.text(.14, .925, ("Models: 40 balanced question orders each. Humans: respondents in each group."
                    if audit["complete"] else "Model repeats: actual n in labels; target n = 40. Humans: respondents in each group."),
         fontsize=10, color="#59636C")
fig.subplots_adjust(left=.14, right=.985, bottom=.1, top=.86, wspace=.16)
save(fig, "baseline_human_boxplots")

condition_order = ["none", "neutral", "somewhat", "quite", "very"]
base_labels = ["No profile", "Neutral", "Somewhat", "Quite", "Very"]
palette = [colors["Human: no board"], colors["Human: board"]] + [colors[c] for c in condition_order]


def persona_values(model, trait):
    result = [humans.loc[humans.group == group, trait].values for group in ["Human: no board", "Human: board"]]
    result += [scores.loc[(scores.model == model) & (scores.condition == condition), trait].values
               for condition in condition_order]
    return result


def persona_labels(model):
    return ["Human: no board (99)", "Human: board (98)"] + [
        f"{label} ({len(scores[(scores.model == model) & (scores.condition == condition)])})"
        for label, condition in zip(base_labels, condition_order)]


fig, axes = plt.subplots(7, 5, figsize=(23, 19))
for row, model in enumerate(intervention_models):
    for k, trait in enumerate(traits):
        ax = axes[row, k]
        boxes(ax, persona_values(model, trait), persona_labels(model), palette, show_labels=k == 0)
        ax.tick_params(axis="both", labelsize=8)
        if k == 0:
            direction = "curiosity" if model == "qwen3-32b" else "warmth"
            ax.text(0, 1.12, f"{names[model]}  /  {direction}", transform=ax.transAxes,
                    fontsize=11, fontweight="bold")
        if row == 6:
            ax.set_xlabel("Score (1-6)")
fig.suptitle("Human and model distributions across persona strengths", x=.12, y=.995,
             ha="left", fontsize=19, fontweight="bold")
fig.text(.12, .973, ("Each model condition: 40 matched, balanced question orders. Human groups: 99 no-board and 98 board questionnaires."
                     if audit["complete"] else "Planned: 40 matched question orders per condition. Actual n in labels. Human groups: 99 no-board and 98 board questionnaires."),
         fontsize=11, color="#59636C")
fig.subplots_adjust(left=.12, right=.985, bottom=.04, top=.915, hspace=.7, wspace=.19)
for k, trait in enumerate(traits):
    position = axes[0, k].get_position()
    fig.text((position.x0 + position.x1) / 2, .945, trait, ha="center", fontsize=12)
save(fig, "persona_human_boxplots")

with PdfPages(OUT / "model_persona_boxplots.pdf") as pdf:
    for model in intervention_models:
        fig, axes = plt.subplots(1, 5, figsize=(20, 5.5))
        for k, trait in enumerate(traits):
            boxes(axes[k], persona_values(model, trait), persona_labels(model), palette, show_labels=k == 0)
            axes[k].set_title(trait, loc="left", pad=12)
            axes[k].set_xlabel("Score (1-6)")
        level = chosen[model]["condition"]
        success = f"{chosen[model]['gameOptimalRuns']}/{chosen[model]['gameTotalRuns']}"
        adjective = "curious" if model == "qwen3-32b" else "warm"
        fig.suptitle(names[model], x=.12, y=.98, ha="left", fontsize=20, fontweight="bold")
        fig.text(.12, .88, f"Game-selected profile: {level} {adjective}; optimal game runs: {success}. " +
                 ("All questionnaire conditions use 40 matched question orders." if audit["complete"]
                  else "Actual questionnaire counts in labels; planned n = 40 per condition."),
                 fontsize=10, color="#59636C")
        fig.subplots_adjust(left=.12, right=.985, bottom=.14, top=.76, wspace=.2)
        pdf.savefig(fig)
        plt.close(fig)

delta_levels = ["neutral", "somewhat", "quite", "very"]
extent = max(1, math.ceil(float(np.nanmax(np.abs(deltas[traits].values))) * 2) / 2 + .25)
fig, axes = plt.subplots(7, 5, figsize=(23, 14.5))
for row, model in enumerate(intervention_models):
    for k, trait in enumerate(traits):
        ax = axes[row, k]
        values = [deltas.loc[(deltas.model == model) & (deltas.condition == condition)
                             & (deltas.reference == "none"), trait].values for condition in delta_levels]
        boxes(ax, values, [f"{v.title()} ({len(data)})" for v, data in zip(delta_levels, values)],
              [colors[c] for c in delta_levels],
              show_labels=k == 0, score=False)
        ax.axvline(0, color="#303840", linewidth=.8, linestyle="--")
        ax.set_xlim(-extent, extent)
        ax.tick_params(axis="both", labelsize=8)
        if k == 0:
            ax.text(0, 1.16, names[model], transform=ax.transAxes, fontsize=11, fontweight="bold")
        if row == 6:
            ax.set_xlabel("Paired change from no profile")
fig.suptitle("Five-trait changes under persona instructions", x=.1, y=.995,
             ha="left", fontsize=19, fontweight="bold")
fig.text(.1, .968, ("One paired difference per matched question order (n = 40 per box). Positive values mean higher questionnaire scores."
                    if audit["complete"] else "One difference per matched question order; actual paired n in labels. Positive values mean higher questionnaire scores."),
         fontsize=11, color="#59636C")
fig.subplots_adjust(left=.1, right=.985, bottom=.045, top=.90, hspace=.95, wspace=.18)
for k, trait in enumerate(traits):
    position = axes[0, k].get_position()
    fig.text((position.x0 + position.x1) / 2, .937, trait, ha="center", fontsize=12)
save(fig, "paired_changes")
print(json.dumps({"figureSets": 4, "completeDataset": audit["complete"], "output": str(OUT)}))
