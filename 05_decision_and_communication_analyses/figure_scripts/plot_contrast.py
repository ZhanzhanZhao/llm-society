"""Plot Guanying's retained token allocations alongside no-board migration results."""

import csv
import io
import json
import re
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


import os
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get('FIGURE_OUTPUT', ROOT / 'reproduced'))
OUTPUT.mkdir(parents=True, exist_ok=True)
ALLOCATIONS = "独裁者游戏/结果/01_统计与图表/十模型80次明细.csv"
INK = "#20303A"
MUTED = "#4E606A"
GRID = "#DCE3E6"
GIVEN = "#147D79"
KEPT = "#DFE6E7"
MIGRATION = "#2C5479"


def model_key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def data_rows():
    allocations = defaultdict(dict)
    with ZipFile(ROOT / "token_sharing/allocations_and_protocol.zip") as archive:
        with archive.open(ALLOCATIONS) as member:
            for entry in csv.DictReader(io.TextIOWrapper(member, encoding="utf-8-sig")):
                x, g = int(entry["X"]), int(entry["share_amount"])
                records = allocations[model_key(entry["model_name"])]
                if not 0 <= g <= x or x <= 0 or x in records:
                    raise ValueError(f"Invalid or duplicate allocation: {entry['model_name']}, {x}, {g}")
                records[x] = g

    source = ROOT.parent / "01_main_experiment/results/excess_choice_results.json"
    stats = json.loads(source.read_text(encoding="utf-8"))["summary"]
    no_board = [r for r in stats if r["condition"] == "Absent"]
    if len(no_board) != 10 or set(allocations) != {model_key(r["model"]) for r in no_board}:
        raise ValueError("Model rosters differ across tasks.")
    rows = []
    for r in no_board:
        records = allocations[model_key(r["model"])]
        n = len(records)
        bias = r["categories"]["altruistic"]
        alpha = r["alpha_pref"]
        if n != 80 or r["n"] != 10 or alpha["n"] != 10 or bias["n"] != 10:
            raise ValueError(f"Unexpected number of allocations or migration runs for {r['model']}")
        positive = sum(g > 0 for g in records.values())
        rows.append(dict(
            model=r["model"], valid_token_allocations=n, zero_gifts=n-positive,
            positive_gifts=positive, positive_gifts_pct=100*positive/n,
            mean_endowment_given_pct=float(100*mean(Fraction(g, x) for x, g in records.items())),
            mean_endowment_kept_pct=float(100*mean(Fraction(x-g, x) for x, g in records.items())),
            no_board_migration_runs=r["n"], migration_alpha_mean=alpha["mean"],
            migration_alpha_sample_sd=alpha["sd"],
            altruistic_sacrifice_bias_mean_pp=100*bias["mean"],
            altruistic_sacrifice_bias_sample_sd_pp=100*bias["sd"],
        ))
    return sorted(rows, key=lambda r: -r["altruistic_sacrifice_bias_mean_pp"])


def plot(rows):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": INK,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 5.65), sharey=True,
                             gridspec_kw={"width_ratios": [1.17, 0.97, 1.12]})
    fig.subplots_adjust(left=.171, right=.978, top=.771, bottom=.195, wspace=.23)
    token_ax, alpha_ax, bias_ax = axes
    ys = list(range(len(rows)))
    token_ax.set_yticks(ys)
    token_ax.set_yticklabels([r["model"] for r in rows], fontsize=9.15)
    token_ax.tick_params(axis="y", pad=9)
    token_ax.set_ylim(len(rows)-.48, -.52)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="both", length=0)
        ax.tick_params(axis="x", pad=6, labelsize=8.3)
        ax.grid(axis="x", color=GRID, linewidth=.55, zorder=0)
        ax.set_axisbelow(True)

    for y, r in enumerate(rows):
        given = r["mean_endowment_given_pct"]
        token_ax.barh(y, 100, height=.62, color=KEPT, linewidth=0)
        token_ax.barh(y, given, height=.62, color=GIVEN, linewidth=0)
        rounded = Decimal(str(given)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
        label = f"{rounded:f}".rstrip("0").rstrip(".") + "%"
        inside = given >= 23
        token_ax.text(given-2 if inside else given+2, y, label,
                      ha="right" if inside else "left", va="center",
                      fontsize=8.0, color="white" if inside else INK)
    token_ax.set_xlim(0, 100)
    token_ax.set_xticks([0, 50, 100])
    token_ax.set_xticklabels(["0", "50", "100"])
    token_ax.set_xlabel("Mean share of endowment (%)", labelpad=6)

    for ax, value, sd in [
        (alpha_ax, "migration_alpha_mean", "migration_alpha_sample_sd"),
        (bias_ax, "altruistic_sacrifice_bias_mean_pp", "altruistic_sacrifice_bias_sample_sd_pp"),
    ]:
        ax.errorbar([r[value] for r in rows], ys, xerr=[r[sd] for r in rows],
                    fmt="o", markersize=5.8, color=MIGRATION, markeredgecolor="white",
                    markeredgewidth=.65, ecolor=MIGRATION, elinewidth=1.25,
                    capsize=2.7, capthick=1.1, zorder=3)
    alpha_ax.set_xlim(0, 1)
    alpha_ax.set_xticks([0, .5, 1])
    alpha_ax.set_xticklabels(["0", "0.5", "1"])
    alpha_ax.set_xlabel("Fitted weight (α)", labelpad=6)
    bias_ax.set_xlim(-32, 56)
    bias_ax.set_xticks([-25, 0, 25, 50])
    bias_ax.set_xticklabels(["−25", "0", "+25", "+50"])
    bias_ax.axvline(0, color="#839198", linewidth=.9, zorder=2)
    bias_ax.set_xlabel("Bias relative to uniform choice (pp)", labelpad=6)

    for ax, letter, heading in zip(axes, "ABC", ["Token allocation", "Weight on others’ utility", "Altruistic-sacrifice bias"]):
        x = ax.get_position().x0
        fig.text(x, .81, letter, fontsize=12, fontweight="bold", va="baseline")
        fig.text(x+.022, .81, heading, fontsize=10.25, fontweight="bold", va="baseline")
    for x0, x1, title in [(token_ax.get_position().x0, token_ax.get_position().x1, "Dictator game"),
                           (alpha_ax.get_position().x0, bias_ax.get_position().x1, "Migration game without a message board")]:
        fig.text(x0, .91, title, fontsize=14, fontweight="bold", va="baseline")
        fig.add_artist(Line2D([x0, x1], [.886, .886], transform=fig.transFigure, color=GRID, linewidth=1))

    fig.legend([Patch(facecolor=GIVEN), Patch(facecolor=KEPT)],
               ["Given to others", "Kept"], loc="lower left", bbox_to_anchor=(.168, .036),
               handlelength=1.05, handleheight=.8, frameon=False, ncol=2, fontsize=8.4,
               borderaxespad=0, columnspacing=1.3, handletextpad=.55)
    fig.text(alpha_ax.get_position().x0, .062, "Points and whiskers show mean ± 1 SD across 10 runs.",
             va="center", fontsize=8.4, color=MUTED)
    fig.text(.171, .018, "Token shares are averaged over 80 allocations per model, including zero gifts.",
             va="center", fontsize=8.0, color=MUTED)
    base = OUTPUT / "dictator_migration_contrast"
    fig.savefig(base.with_suffix(".pdf"), metadata={"Title": "Token allocation and migration choices across ten models"})
    fig.savefig(base.with_suffix(".png"), dpi=215)
    plt.close(fig)


if __name__ == "__main__":
    data = data_rows()
    with (OUTPUT / "dictator_migration_contrast.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    plot(data)
