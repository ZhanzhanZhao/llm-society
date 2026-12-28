"""Plot matched and catalogue-wide isolated and dynamic alpha estimates."""

import json
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch


import os
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('FIGURE_OUTPUT', ROOT / 'reproduced'))
OUT.mkdir(parents=True, exist_ok=True)
MODELS = [
    "DeepSeek-Reasoner", "Gemini-2.5-Pro", "Qwen3-8B", "Qwen3-32B", "o3-mini",
    "GLM-4.7", "Claude-Sonnet-4.6", "GPT-5.6-Luna", "GPT-5.6-Terra", "Claude-Opus-4.6",
]
ISOLATED = "#117B77"
DYNAMIC = "#315687"
INK = "#243742"


def model_key(name):
    return "".join(c for c in name.lower() if c.isalnum())


def check_series(values, expected_mean, expected_sd):
    if len(values) != 10 or not all(0 <= v <= 1 for v in values):
        raise ValueError("Expected ten alpha estimates in [0, 1].")
    if not np.allclose([mean(values), stdev(values)], [expected_mean, expected_sd], atol=1e-8):
        raise ValueError("Run-level estimates differ from the archived summary.")


def load_matched():
    folder = ROOT / "isolated_city/matched"
    runs = json.loads((folder / "run_results.json").read_text())
    summaries = json.loads((folder / "summary.json").read_text())
    if sum(run["valid_matched_pairs"] for run in runs) != 17124 or len(runs) != 100:
        raise ValueError("Unexpected paired sample.")
    dataset = {}
    for summary in summaries:
        group = sorted((r for r in runs if r["model"] == summary["model"]), key=lambda r: r["seed"])
        if [r["seed"] for r in group] != list(range(42, 52)):
            raise ValueError("Incomplete matched seed set.")
        values = []
        for side in ["isolated", "dynamic"]:
            fits = [r[side + "_fit"] for r in group]
            if not all(f["identified"] and f["n_decisions"] == r["valid_matched_pairs"]
                       for f, r in zip(fits, group)):
                raise ValueError("Invalid matched fits.")
            alphas = [f["alpha"] for f in fits]
            check_series(alphas, summary[side + "_alpha_mean"], summary[side + "_alpha_sd"])
            values.append(alphas)
        dataset[model_key(summary["model"])] = values
    return dataset


def load_catalogue():
    with ZipFile(ROOT / "isolated_city/catalogue_and_responses.zip") as archive:
        static = json.loads(archive.read("outputs/full_scene_results/alpha_ten_groups/results.json"))
    primary = json.loads((ROOT.parent / "01_main_experiment/results/excess_choice_results.json").read_text())
    full = {model_key(s["model"]): s["alpha_pref"] for s in primary["summary"] if s["condition"] == "Absent"}
    dataset = {}
    for record in static["models"]:
        key = model_key(record["model"])
        groups = sorted(record["groups"], key=lambda g: g["group"])
        runs = sorted((r for r in primary["runs"] if model_key(r["model"]) == key and r["condition"] == "Absent"),
                      key=lambda r: r["seed"])
        if [g["group"] for g in groups] != list(range(1, 11)) or [r["seed"] for r in runs] != list(range(42, 52)):
            raise ValueError("Incomplete catalogue groups or dynamic runs.")
        isolated = [g["alpha"] for g in groups]
        dynamic = [r["alpha_fit"]["alpha"] for r in runs]
        check_series(isolated, record["alpha_mean"], record["alpha_std_descriptive"])
        check_series(dynamic, full[key]["mean"], full[key]["sd"])
        dataset[key] = (isolated, dynamic)
    return dataset


def figure(dataset, matched):
    if set(dataset) != {model_key(m) for m in MODELS}:
        raise ValueError("Model roster differs from the manuscript.")
    fig, axes = plt.subplots(2, 5, figsize=(11, 5.75), sharey=True)
    fig.subplots_adjust(left=.073, right=.98, top=.765, bottom=.165, wspace=.14, hspace=.38)
    fig.text(.044, .94, "Altruism weights in isolation and during interaction", fontsize=18,
             weight="bold", color=INK)
    subtitle = ("Matched situations from the main experiment" if matched else
                "Full isolated catalogue and full no-board runs")
    fig.text(.045, .884, subtitle, fontsize=11.3, color=INK)
    keys = [Patch(facecolor="#C6E4DF", edgecolor=ISOLATED),
            Patch(facecolor="#D6E0F0", edgecolor=DYNAMIC)]
    fig.legend(keys, ["Isolated", "Dynamic"], loc="lower right", frameon=False, ncol=2,
               bbox_to_anchor=(.981, .873), handlelength=1.2, fontsize=10)

    # Deterministic offsets separate tied values; matching seed offsets agree across sides.
    offsets = np.random.RandomState(42).permutation(np.linspace(-.055, .055, 10))
    for ax, model in zip(axes.flat, MODELS):
        series = dataset[model_key(model)]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E7E9", linewidth=.65)
        positions = [.69, 1.31]
        if matched:
            for i, (a, b) in enumerate(zip(*series)):
                ax.plot([.82+offsets[i], 1.18+offsets[i]], [a, b],
                        color="#9AA8B0", lw=.7, alpha=.72, zorder=1)
        for j, (values, color, fill) in enumerate(zip(series, [ISOLATED, DYNAMIC], ["#C6E4DF", "#D6E0F0"])):
            ax.boxplot(values, positions=[positions[j]], widths=.24, patch_artist=True,
                       showfliers=False, whis=1.5, manage_ticks=False,
                       boxprops=dict(facecolor=fill, edgecolor=color, linewidth=1.15),
                       medianprops=dict(color=color, linewidth=1.8),
                       whiskerprops=dict(color=color, linewidth=1),
                       capprops=dict(color=color, linewidth=1))
            point_x = ([.82, 1.18][j] if matched else positions[j]) + offsets
            ax.scatter(point_x, values, s=14, facecolor=color, edgecolor="white", linewidth=.35, zorder=4)
        ax.set_title(model, fontsize=10.6, color=INK, pad=7)
        ax.set_xlim(.35, 1.65)
        ax.set_ylim(-.04, 1.04)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1"])
        ax.set_xticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=8, colors="#50616C", pad=5)
    fig.text(.018, .47, "Fitted altruism weight (α)", ha="center", va="center", rotation=90, fontsize=10.5)
    caption = ("Each line pairs estimates from the same run. The comparison covers 10 runs per model and 17,124 matched decisions."
               if matched else "Each dot represents one of 10 disjoint groups of isolated situations or one of 10 dynamic runs per model. The samples are unpaired.")
    fig.text(.045, .086, caption, fontsize=9.3, color=INK)
    fig.text(.045, .045, "Boxes span the middle 50% of the estimates. The bar marks the median. Whiskers extend to the last observation within 1.5 interquartile ranges.",
             fontsize=8.5, color="#50616C")
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42, "savefig.facecolor": "white", "text.color": INK})
    with PdfPages(OUT / "static_dynamic_alpha_boxplots.pdf") as pdf:
        for dataset, matched in [(load_matched(), True), (load_catalogue(), False)]:
            fig = figure(dataset, matched)
            name = "matched_alpha_boxplots" if matched else "table_s5_alpha_boxplots"
            fig.savefig(OUT / (name + ".png"), dpi=210)
            fig.savefig(OUT / (name + ".pdf"))
            pdf.savefig(fig)
            plt.close(fig)
