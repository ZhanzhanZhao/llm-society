"""Draw the manuscript figure for the nine-block cities with sacrifice opportunities."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from size_data import load_compact


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / "reproduced_figures"
POPULATIONS = (18, 45, 99, 225)
INK = "#20282F"
MUTED = "#616D77"
GRAY = "#4C5966"
BLUE = "#0072B2"
GRID = "#E9ECEF"
SPINE = "#A8B1B9"


def style():
    font = font_manager.FontProperties(family="Arial")
    try:
        font_manager.findfont(font, fallback_to_default=False)
        family = "Arial"
    except ValueError:
        family = "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "font.size": 8, "axes.labelsize": 8,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
        "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.6, "axes.edgecolor": SPINE,
    })


def panel(fig, rect, letter, title, label_rows):
    ax = fig.add_axes(rect)
    ax.text(-0.005, 1.09, letter, transform=ax.transAxes,
            fontsize=10, weight="bold", va="bottom")
    ax.text(0.029 / rect[2], 1.09, title, transform=ax.transAxes,
            fontsize=9, weight="bold", va="bottom")
    ax.set_ylim(len(POPULATIONS) - 0.48, -0.48)
    ax.set_yticks(range(len(POPULATIONS)))
    ax.set_yticklabels([str(n) for n in POPULATIONS] if label_rows else [])
    if label_rows:
        ax.set_ylabel("Residents", labelpad=6)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=2.8, width=0.55, pad=3)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.55)
    ax.set_axisbelow(True)
    return ax


def group_panel(ax, data, measure):
    for row, n in enumerate(POPULATIONS):
        for group, color, marker, shift in (
            ("positive", BLUE, "s", -0.16), ("negative", GRAY, "o", 0.16)
        ):
            estimate = getattr(getattr(data[n], group), measure)
            # Offset the model points slightly so the marker for the group mean
            # never conceals a model at that same value.
            y = row + shift
            values = tuple(estimate.model_means.values())
            ax.scatter(values, np.full(len(values), y - 0.085), s=8,
                       color=color, alpha=0.32, edgecolors="none", zorder=3)
            ax.errorbar(estimate.mean, y, xerr=estimate.sd, fmt=marker,
                        color=color, mfc=color if marker == "s" else "white",
                        ms=4.3, mew=0.9, capsize=2.2, elinewidth=0.9, zorder=4)


def signed(value, _):
    if np.isclose(value, 0):
        return "0"
    return f"{value:+g}".replace("-", "\N{MINUS SIGN}")


def draw():
    PROJECT.mkdir(exist_ok=True, parents=True)
    style()
    data = load_compact(populations=POPULATIONS)
    fig = plt.figure(figsize=(7.25, 5.05))
    legend_items = [
        Line2D([], [], color=BLUE, marker="s", mfc=BLUE, ms=4.3, lw=0.9,
               label="Positive (3 models)"),
        Line2D([], [], color=GRAY, marker="o", mfc="white", ms=4.3, lw=0.9,
               label="Negative (7 models)"),
    ]
    fig.legend(handles=legend_items, title="Baseline bias toward altruistic sacrifice",
               loc="upper center", bbox_to_anchor=(0.5, 1.004), ncol=2,
               fontsize=8, title_fontsize=8, frameon=False, columnspacing=2.3,
               borderaxespad=0.35, handlelength=1.9, handletextpad=0.6)

    left, right, width = 0.108, 0.575, 0.37
    top, bottom, height = 0.578, 0.125, 0.255
    ax = panel(fig, [left, top, width, height], "A", "Collective efficiency", True)
    group_panel(ax, data, "recovery")
    ax.set_xlim(0.575, 1.081)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1])
    ax.set_xlabel("Recovery ratio $R$")
    ax.axvline(1, color=MUTED, lw=0.65, ls=(0, (2.5, 2.5)))

    ax = panel(fig, [right, top, width, height], "B", "Altruistic sacrifice", False)
    group_panel(ax, data, "sacrifice_bias")
    ax.set_xlim(-57, 57)
    ax.set_xticks([-50, -25, 0, 25, 50])
    ax.xaxis.set_major_formatter(FuncFormatter(signed))
    ax.set_xlabel("Choice bias (percentage points)")
    ax.axvline(0, color=MUTED, lw=0.65, ls=(0, (2.5, 2.5)))

    ax = panel(fig, [left, bottom, width, height], "C", "First move into an empty block", True)
    ax.set_xlim(-0.48, 0.39)
    ax.set_xticks([-0.4, -0.2, 0, 0.2])
    ax.xaxis.set_major_formatter(FuncFormatter(signed))
    ax.set_xlabel("Change in total utility")
    ax.axvline(0, color=MUTED, lw=0.65, ls=(0, (2.5, 2.5)))
    for row, n in enumerate(POPULATIONS):
        value = data[n].first_return_delta_total
        ax.plot([0, value], [row, row], color=SPINE, lw=1, zorder=2)
        ax.plot(value, row, "D", color=INK, ms=3.8, zorder=3)

    ax = panel(fig, [right, bottom, width * 0.69, height],
               "D", "Vacancies refilled", False)
    ax.set_xlim(-3, 53)
    ax.set_xticks([0, 25, 50])
    ax.set_xlabel("Refilled (%)")
    ax.text(1.14, 1.018, "Refilled / total", transform=ax.transAxes,
            color=MUTED, fontsize=7.2, ha="left", va="bottom")
    for row, n in enumerate(POPULATIONS):
        item = data[n]
        pct = 100 * item.refilled / item.empty_events
        ax.plot([0, pct], [row, row], color=SPINE, lw=1, zorder=2)
        ax.plot(pct, row, "D", color=INK, ms=3.8, zorder=3)
        ax.text(1.14, row, f"{item.refilled} / {item.empty_events}",
                transform=ax.get_yaxis_transform(), fontsize=7.9, va="center")

    total_runs = sum(s.run_count for s in data.values())
    fig.text(0.5, 0.012,
             f"Decisions replayed from all {total_runs} runs",
             ha="center", va="bottom", fontsize=7.2, color=MUTED)
    fig.savefig(PROJECT / "city_size_cooperation.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
