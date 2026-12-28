"""Compare token shares with normalized weights from the main experiment."""

from plot_contrast import GIVEN, GRID, INK, MIGRATION, MUTED, OUTPUT, data_rows

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot_alpha_comparison(rows):
    rows = sorted(rows, key=lambda row: row["migration_alpha_mean"], reverse=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(9, 5.8))
    fig.subplots_adjust(left=.215, right=.965, bottom=.19, top=.785)
    for y, row in enumerate(rows):
        share = row["mean_endowment_given_pct"]
        alpha = row["migration_alpha_mean"]
        other_weight = 100 * alpha / (1 + alpha)
        ax.plot([share, other_weight], [y, y], color="#A7B2B9", linewidth=1.35, zorder=1)
        ax.plot(share, y, marker="o", color=GIVEN, markeredgecolor="white",
                markeredgewidth=.85, markersize=7.8, zorder=2)
        ax.plot(other_weight, y, marker="D", color=MIGRATION, markeredgecolor="white",
                markeredgewidth=.85, markersize=7.4, zorder=3)
        for value, color, is_left in [(share, GIVEN, share <= other_weight),
                                      (other_weight, MIGRATION, share > other_weight)]:
            label = f"{value:.1f}".rstrip("0").rstrip(".") + "%"
            ax.annotate(label, (value, y),
                        xytext=(-6 if is_left else 6, 0), textcoords="offset points",
                        ha="right" if is_left else "left", va="center", color=color,
                        fontsize=8.0, zorder=4)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row["model"] for row in rows])
    ax.set_ylim(len(rows) - .5, -.55)
    ax.set_xlim(-7, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="both", which="both", length=0, pad=7, colors=INK)
    ax.grid(axis="x", which="major", linewidth=.75, color=GRID)
    ax.set_axisbelow(True)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.text(.055, .93, "Token sharing and the weight on others’ utility", fontsize=17,
             fontweight="bold", va="center")
    keys = [Line2D([], [], marker=mark, markersize=7, linestyle="none", color=color)
            for mark, color in [("o", GIVEN), ("D", MIGRATION)]]
    fig.legend(keys, ["Dictator game · share of tokens given", "Main experiment · normalized weight on others’ utility"],
               loc="center left", bbox_to_anchor=(.052, .855), ncol=2, frameon=False,
               handlelength=.95, handletextpad=.45, columnspacing=1.65, borderaxespad=0)
    fig.text(.055, .072, "Token shares are means across 80 allocations. Fitted weights use each model’s mean α across 10 no-board runs.",
             color=MUTED, fontsize=8.8)
    fig.text(.055, .036, "The normalized weight is α/(1 + α), so 50% corresponds to equal weights on own and others’ utility.",
             color=MUTED, fontsize=9)
    target = OUTPUT / "dictator_vs_migration_normalized"
    fig.savefig(target.with_suffix(".png"), dpi=220, facecolor="white")
    fig.savefig(target.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot_alpha_comparison(data_rows())
