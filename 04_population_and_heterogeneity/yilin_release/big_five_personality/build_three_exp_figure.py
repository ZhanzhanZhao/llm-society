"""Heatmap figure for the three experiments (mixing, mixing with identities, persona share).

Reads the final tables from the dashboard snapshot (results/final_tables_2026-10-11.json; fetched from the Mac
dashboard when the file is missing) and writes results/figures/fig_three_experiments.png.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.abspath(__file__))
SNAP = os.path.join(ROOT, "results", "final_tables_2026-10-11.json")
OUT = os.path.join(ROOT, "results", "figures", "fig_three_experiments.png")
COLS = ["0%", "20%", "40%", "60%", "80%", "100%"]
ORDER12 = ["GLM-4.7 + Gemini-2.5-Pro", "GPT-5.6-Terra + Gemini-2.5-Pro", "Claude-Opus-4.6 + Gemini-2.5-Pro",
           "o3-mini + Gemini-2.5-Pro", "Qwen3-32B + Gemini-2.5-Pro", "Claude-Sonnet-4.6 + Gemini-2.5-Pro",
           "GPT-5.6-Luna + Gemini-2.5-Pro", "GPT-5.6-Luna + DeepSeek-Reasoner", "GPT-5.6-Luna + Qwen3-8B"]
ORDER3 = ["GPT-5.6-Terra · quite warm", "GPT-5.6-Terra · very warm", "GPT-5.6-Luna · very warm", "GPT-5.6-Luna · quite warm",
          "GLM-4.7 · quite warm", "GLM-4.7 · very warm", "Claude-Sonnet-4.6 · quite warm", "Claude-Sonnet-4.6 · very warm",
          "Qwen3-32B · very curious", "Qwen3-32B · quite curious", "o3-mini · very warm", "o3-mini · quite warm",
          "Claude-Opus-4.6 · quite warm", "Claude-Opus-4.6 · very warm"]


def load():
    if not os.path.exists(SNAP):
        import requests
        s = requests.get(__import__("os").environ.get("FIGURE_RESULTS_URL", ""), timeout=60).json()
        json.dump({"time": s["time"], "experiments": s["experiments"]}, open(SNAP, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return json.load(open(SNAP, encoding="utf-8"))["experiments"]


def panel(ax, exp, order, title, xlabel, first_col, last_col):
    rows = {r["label"]: r["cells"] for r in exp["rows"]}
    cmap = LinearSegmentedColormap.from_list("poa", ["#f6c79b", "#fbf3c4", "#bfe3a8", "#6fbf73"])
    for i, lab in enumerate(order):
        cells = rows[lab]
        marked = False
        for j, c in enumerate(cells):
            v = c["poa"]
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=cmap(float(min(1.0, max(0.0, (v - 0.85) / 0.15)))), edgecolor="white", lw=1.5))
            full = c["opt"] == c["done"] == c["total"]
            ax.text(j + 0.5, i + 0.5, f"{v:.3f}", ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if full else "normal", color="#1b2a1f")
            if full and not marked and first_col <= j <= last_col:  # smallest share at which every seed reaches the optimum
                ax.add_patch(Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, fill=False, edgecolor="#1b2a1f", lw=1.6))
                marked = True
    ax.set_xlim(0, len(COLS))
    ax.set_ylim(len(order), 0)
    ax.set_xticks([x + 0.5 for x in range(len(COLS))], COLS, fontsize=8.5)
    ax.set_yticks([y + 0.5 for y in range(len(order))], [o.replace("-2.5-Pro", "").replace("-Reasoner", "-R") for o in order], fontsize=8.5)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(xlabel, fontsize=9, labelpad=5)
    ax.annotate(title, xy=(-0.36, 1.0), xycoords="axes fraction", xytext=(0, 30), textcoords="offset points",
                fontsize=10.5, fontweight="bold", ha="left", va="bottom")
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    e = load()
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 10.6), gridspec_kw={"height_ratios": [9, 9, 14], "hspace": 0.36})
    panel(axes[0], e["exp1"], ORDER12, "(a) Model mixing", "Share of the altruistic model", 1, 4)
    panel(axes[1], e["exp2"], ORDER12, "(b) Mixing, identities disclosed", "Share of the altruistic model", 1, 4)
    panel(axes[2], e["exp3"], ORDER3, "(c) Persona for a share of agents", "Share of agents with the persona", 1, 5)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()
