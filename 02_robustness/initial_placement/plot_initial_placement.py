"""Plot the 100 run records underlying the two initial-placement tables."""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
PICS = Path(os.environ.get("LLM_SOCIETY_OUTPUT", ".")).resolve()
PICS.mkdir(parents=True, exist_ok=True)
PLACEMENTS = ("random", "0.7")
BOARDS = ("no_bbs", "with_bbs")
COLORS = ("#546575", "#775698")
GRID = "#DDE2E6"
INK = "#25313A"


def load_pairs():
    records = json.loads((HERE / "run_estimates.json").read_text())
    keyed = {(r["board"], r["initialization"], r["row"]): r for r in records}
    expected = {(b, p, i) for b in BOARDS for p in PLACEMENTS for i in range(1, 26)}
    if len(records) != len(expected) or set(keyed) != expected:
        raise ValueError("Expected 25 distinct entries in each of the four conditions")
    pairs = {}
    for board in BOARDS:
        pairs[board] = [
            tuple(keyed[board, placement, i] for placement in PLACEMENTS)
            for i in range(1, 26)
        ]
        if any(a["model"] != b["model"] for a, b in pairs[board]):
            raise ValueError("Paired rows must refer to the same model")
    return pairs


def optimal(record):
    return record["endpoint_counts"] == [25] * 9


def draw():
    pairs = load_pairs()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "axes.edgecolor": "#98A3AB", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.96),
                             gridspec_kw={"width_ratios": [1, 1.23, 1.23]})
    fig.subplots_adjust(left=.075, right=.986, top=.75, bottom=.22, wspace=.47)
    for ax, title in zip(axes, ("A   Collective optimum", "B   Without message board",
                                "C   With message board")):
        ax.set_title(title, loc="left", fontsize=8.6, weight="bold", pad=9)
        ax.tick_params(length=2.7, width=.6, pad=3, labelsize=7.3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.55)

    ax = axes[0]
    group_x = np.arange(len(BOARDS))
    for index, (offset, color) in enumerate(zip((-.18, .18), COLORS)):
        counts = [sum(optimal(pair[index]) for pair in pairs[board]) for board in BOARDS]
        ax.bar(group_x + offset, counts, width=.31, color=color, zorder=2)
        for x, count in zip(group_x + offset, counts):
            ax.text(x, count + .55, str(count), ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-.49, 1.49)
    ax.set_ylim(0, 25)
    ax.set_yticks(range(0, 26, 5))
    ax.set_ylabel("Runs reaching optimum (of 25)")
    ax.set_xticks(group_x)
    ax.set_xticklabels(["Without\nboard", "With\nboard"])

    for ax, board in zip(axes[1:], BOARDS):
        for pair in pairs[board]:
            ax.plot([r["bias"]["altruistic"] for r in pair],
                    [r["recovery"] for r in pair], color="#CBD0D4", lw=.65, zorder=1)
        for index, (color, marker) in enumerate(zip(COLORS, ("o", "D"))):
            subset = [pair[index] for pair in pairs[board]]
            ax.scatter([r["bias"]["altruistic"] for r in subset],
                       [r["recovery"] for r in subset], s=17, marker=marker,
                       facecolors="none" if index == 0 else color, edgecolors=color,
                       linewidths=.85 if index == 0 else .35, zorder=3-index)
        ax.axvline(0, color="#768089", lw=.75, ls=(0, (3, 2)), zorder=0)
        ax.set_xlim(-29, 56)
        ax.set_ylim(.47, 1.046)
        ax.set_yticks([.5, .6, .7, .8, .9, 1])
        ax.set_xticks([-20, 0, 20, 40])
        ax.set_xlabel("Altruistic-sacrifice bias (pp)")
    axes[1].set_ylabel("Final recovery, $R$")
    axes[2].tick_params(axis="y", labelleft=False)

    legend = [Line2D([], [], linestyle="none", marker=marker, markersize=5,
                     markerfacecolor=face, markeredgecolor=color, label=label)
              for marker, face, color, label in
              [("o", "none", COLORS[0], "Random placement"),
               ("D", COLORS[1], COLORS[1], "Deliberately uneven placement")]]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.53,.99),
               ncol=2, frameon=False, handletextpad=.45, columnspacing=2.3, fontsize=8)
    fig.savefig(PICS / "initial_placement_outcomes.pdf", facecolor="white")
    fig.savefig(PICS / "initial_placement_outcomes.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
