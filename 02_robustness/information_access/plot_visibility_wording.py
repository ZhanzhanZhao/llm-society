"""Plot the S6.3 visibility and wording comparisons from the replayed city decisions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
PICS = Path.cwd()
MODELS = ["Qwen3-8B", "DeepSeek-Reasoner", "Gemini 3.1 Flash-Lite (High)", "o3-mini"]
PROMPTS = ["original", "paraphrase", "reordered"]
VISIBILITY = ["all", "neighborhood", "own"]
BOARD_STYLES = {
    False: dict(color="#4C5966", marker="o", markerfacecolor="white", linestyle="--"),
    True: dict(color="#0072B2", marker="s", markerfacecolor="#0072B2", linestyle="-"),
}
INK = "#20282F"
GRID = "#DFE4E8"
LABELS = {
    "R": "Recovery ratio, $R$",
    "sacrifice": "Altruistic-sacrifice\nbias (pp)",
    "alpha": "Weight on others’\nutility, $\\alpha$",
}
SCALES = {
    "R": ((-.58, 1.14), [-.5, 0, .5, 1]),
    "sacrifice": ((-65, 55), [-60, -30, 0, 30]),
    "alpha": ((-.06, 1.09), [0, .5, 1]),
}


def metric_value(run, metric):
    return run["bias_pp"]["altruistic"] if metric == "sacrifice" else run[metric]


def populate_panel(ax, runs, metric):
    (low, high), ticks = SCALES[metric]
    ax.set_ylim(low, high)
    ax.set_yticks(ticks)
    ax.set_xlim(-.30, 2.30)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Full", "Neighborhood", "Own\nblock"])
    ax.grid(axis="y", linewidth=.55, color=GRID)
    if metric in ("R", "sacrifice"):
        ax.axhline(0, color="#85919B", linewidth=.8, zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=.6, pad=3, labelsize=7.3)
    ax.spines["bottom"].set_linewidth(.6)
    ax.spines["left"].set_linewidth(.6)
    for board, style in BOARD_STYLES.items():
        x = np.arange(3) + (.07 if board else -.07)
        series = [runs[v, board] for v in VISIBILITY]
        ys = [metric_value(run, metric) for run in series]
        if any(y is not None and not low < y < high for y in ys):
            raise ValueError(f"Plot limits would clip {metric}: {ys}")
        ax.plot(x, [np.nan if y is None else y for y in ys],
                linewidth=1.05, markersize=4.5, markeredgewidth=.8, zorder=3, **style)
        for xi, y, run in zip(x, ys, series):
            if y is None:
                other_board = runs[run["visibility"], not board]
                both_missing = metric_value(other_board, metric) is None
                if both_missing and board:
                    continue
                x_label = round(xi) if both_missing else xi
                color = INK if both_missing else style["color"]
                ax.text(x_label, .54, "n.e.", color=color, transform=ax.get_xaxis_transform(),
                        fontsize=7, va="center", ha="center", zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.3))
            if metric == "R" and run["capped_without_stopping_criterion"]:
                ax.annotate("†", (xi, y), xytext=(1.4, 3.2), textcoords="offset points",
                            color=style["color"], fontsize=8, zorder=5)


def plot_grid(columns, titles, metrics, output):
    nr, nc = len(metrics), len(columns)
    fig, axes = plt.subplots(nr, nc, figsize=(7.16, 1.23 * nr + 1.15), sharey="row")
    fig.subplots_adjust(left=.128, right=.99, top=.84 if nr == 2 else .86,
                        bottom=.19 if nr == 2 else .15, wspace=.19, hspace=.30)
    for ci, (runs, title) in enumerate(zip(columns, titles)):
        axes[0, ci].set_title(title, fontsize=9, fontweight="semibold", pad=8)
        for ri, metric in enumerate(metrics):
            ax = axes[ri, ci]
            populate_panel(ax, runs, metric)
            if ri < nr - 1:
                ax.tick_params(axis="x", labelbottom=False, length=0)
            if not ci:
                ax.set_ylabel(LABELS[metric], fontsize=8, labelpad=5)
                fig.text(.012, ax.get_position().y1, chr(ord("A") + ri),
                         ha="left", va="top", fontsize=10, fontweight="bold")
    handles = [Line2D([], [], label=label, linewidth=1.2, markersize=4.5, **BOARD_STYLES[b])
               for b, label in [(False, "Without board"), (True, "With board")]]
    if any(r["capped_without_stopping_criterion"] for c in columns for r in c.values()):
        handles.append(Line2D([], [], label="12-round cap", linestyle="none",
                              color=INK, marker=r"$\dagger$", markersize=7))
    if "alpha" in metrics and any(r["alpha"] is None for c in columns for r in c.values()):
        handles.append(Line2D([], [], label="Estimate unavailable", linestyle="none",
                              color=INK, marker=r"$\mathrm{n.e.}$", markersize=10, markeredgewidth=.2))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .99),
               ncol=len(handles), frameon=False, fontsize=7.5, handlelength=1.9,
               handletextpad=.55, columnspacing=1.8, borderaxespad=0)
    fig.text(.55, .012, "Information available to each resident", ha="center", fontsize=8)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "visibility_wording_measures.json")
    parser.add_argument("--output", type=Path, default=PICS)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#A4ADB4",
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    runs = json.loads(args.data.read_text())["runs"]
    optional = [run for run in runs if run["protocol"] == "optional_board"]
    indexed = {(r["model"], r["prompt"], r["visibility"], r["board"]): r for r in optional}
    if len(indexed) != len(optional) or len(indexed) != 36:
        raise ValueError("Expected one run for each of the 36 unique optional-board conditions")

    def column(model, prompt):
        return {(v, b): indexed[model, prompt, v, b] for v in VISIBILITY for b in BOARD_STYLES}

    plot_grid([column(model, "original") for model in MODELS],
              ["Qwen3-8B", "DeepSeek-Reasoner", "Gemini 3.1 Flash-Lite\n(High)", "o3-mini"],
              ["R", "sacrifice", "alpha"], args.output / "visibility_board.pdf")
    plot_grid([column(MODELS[0], prompt) for prompt in PROMPTS],
              ["Original prompt", "Equivalent rewording", "Reordered instructions"],
              ["R", "sacrifice"], args.output / "prompt_robustness.pdf")


if __name__ == "__main__":
    main()
