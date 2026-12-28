"""Publication-sized GSD=1 figures from the existing audited table calculations.

This script reuses saved per-run/policy estimates. It neither refits preferences
nor simulates trajectories. PDF and SVG remain vector artwork; raster exports
are rendered directly at 600 dpi, not enlarged from screenshots.

Run with an environment containing matplotlib, numpy, Pillow and pypdf:
    python plot_gsd1_figures.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D

from render_gsd1_multiseed import (
    DISPLAY_CATEGORIES, grouped_rows, load_references, validate_payload,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SOURCE = HERE.parent / "results"
FIGURE_WIDTH = 7.25  # inches; 184.15 mm
FIGURE_HEIGHT = 6.10
DPI = 600
ABSENT = "#4C5966"
PRESENT = "#0072B2"
INDIVIDUAL = "#ACB6C0"
INK = "#20282F"
MUTED = "#616D77"
GRID = "#E9ECEF"
REF_BG = "#F2F4F6"
S = 1 / (1 + math.sqrt(1 / 3))
METRICS = ("R", "alpha") + DISPLAY_CATEGORIES
# The optional archived baseline figure retains its original metric order.
# The active manuscript figure follows choices -> utility weights -> outcomes.
PRIMARY_METRICS = ("R", "alpha")
MAIN_PANEL_ORDER = ("choice_bias", "alpha", "R")
PRIMARY_LABELS = {"R": "R", "alpha": "α"}
PRIMARY_TITLES = {"R": "Welfare\nrecovery", "alpha": "Altruism\nweight"}
CHOICE_CATEGORIES = ("altruistic", "win_win", "egoistic")
CHOICE_HEADERS = ("Altruistic\nsacrifice", "Win-win", "Egoistic\ngain")
COMMUNICATION_CHOICE_LIMITS_PP = {
    "altruistic": (-45, 55),
    "win_win": (-20, 65),
    "egoistic": (-80, 30),
}
COMMUNICATION_CHOICE_TICKS_PP = {
    "altruistic": (-45, 0, 55),
    "win_win": (-20, 0, 20, 40, 65),
    "egoistic": (-80, -40, 0, 30),
}
REFERENCE_GUIDE_STYLES = (
    {"kind": "Human", "condition": "Absent", "label": "Human without board",
     "color": "#D55E00", "linestyle": (0, (4, 2))},
    {"kind": "Human", "condition": "Present", "label": "Human with board",
     "color": "#009E73", "linestyle": (0, (2, 2))},
    {"kind": "RL", "condition": "Absent", "label": "MARL without board",
     "color": "#CC79A7", "linestyle": (0, (5, 2, 1, 2))},
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_style() -> str:
    """Use readable, consistent type at the actual publication size."""
    font_path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    for name in ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"):
        path = font_path.with_name(name)
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    family = "Arial" if font_path.exists() else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 8,
        "axes.linewidth": .6,
        "lines.linewidth": .8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": family + ":italic",
        "mathtext.bf": family + ":bold",
    })
    return family


def summary_stats(row: dict) -> dict:
    return {
        "R": row["macro"]["welfare_recovery"],
        "alpha": row["alpha_pref"],
        **{category: row["categories"][category] for category in DISPLAY_CATEGORIES},
    }


def moments(values: list[float]) -> dict:
    values = np.asarray(values, dtype=float)
    return {"n": len(values), "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else None}


def check_stats(values: list[float], expected: dict) -> None:
    actual = moments(values)
    assert actual["n"] == expected["n"]
    for key in ("mean", "sd"):
        if expected[key] is None:
            assert actual[key] is None
        else:
            assert math.isclose(actual[key], expected[key], rel_tol=1e-10, abs_tol=1e-12)


def build_data() -> dict:
    payload = json.loads((SOURCE / "excess_choice_results.json").read_text())
    validate_payload(payload)
    references = load_references(SOURCE / "reference_baselines.json")
    lookup = {(row["model"], row["condition"]): row for row in payload["summary"]}
    order = [row["model"] for _, rows in grouped_rows(payload["summary"], "Absent") for row in rows]
    populations = []
    for name in order:
        conditions = {}
        for condition in ("Absent", "Present"):
            runs = [r for r in payload["runs"] if r["model"] == name and r["condition"] == condition]
            stats = summary_stats(lookup[name, condition])
            individual = []
            for run in runs:
                assert run["alpha_fit"]["identified"]
                individual.append({
                    "unit": "LLM run", "archive_seed_label": run["seed"],
                    "seed_verified": run["seed_verified"],
                    "R": run["macro"]["welfare_recovery"],
                    "alpha": run["alpha_fit"]["alpha"],
                    **{category: run["categories"][category]["excess_rate"]
                       for category in DISPLAY_CATEGORIES},
                })
            for metric in METRICS:
                check_stats([r[metric] for r in individual], stats[metric])
            conditions[condition] = {"summary": stats, "individual": individual}
        populations.append({"model": name, "kind": "LLM", "conditions": conditions})

    human = {}
    for row in references:
        if row["reference_type"] != "human_session":
            continue
        stats = summary_stats(row)
        human[row["condition"]] = {
            "summary": stats,
            "individual": [{"unit": "human session", **{m: stats[m]["mean"] for m in METRICS}}],
        }
    populations.append({"model": "Human", "kind": "Human", "conditions": human})

    benchmark_path = ROOT / "03_reference_populations/reinforcement_learning/Code_modification/marl_benchmark/benchmark_results.json"
    benchmark = json.loads(benchmark_path.read_text())
    assert benchmark["verification"]["status"] == "passed"
    suite = benchmark["suites"]["matched_greedy"]
    rl_row = next(r for r in references if r["reference_type"] == "marl_trained")
    stats = summary_stats(rl_row)
    individual = [{
        "unit": "trained policy (mean of 11 evaluations)",
        "training_seed": row["training_seed"],
        "R": (row["macro"]["poa"] - S) / (1 - S),
        "alpha": row["alpha"],
        **{category: row["categories"][category]["excess_rate"] for category in DISPLAY_CATEGORIES},
    } for row in suite["seed_rows"]]
    assert len(individual) == 10
    for metric in METRICS:
        check_stats([r[metric] for r in individual], stats[metric])
    populations.append({"model": "RL (MARL)", "kind": "RL",
                        "conditions": {"Absent": {"summary": stats, "individual": individual}}})

    changes = []
    for population in populations:
        if "Present" not in population["conditions"]:
            continue
        a = population["conditions"]["Absent"]["summary"]
        p = population["conditions"]["Present"]["summary"]
        changes.append({"model": population["model"], "kind": population["kind"],
                        **{metric: p[metric]["mean"] - a[metric]["mean"] for metric in METRICS}})

    return {
        "schema_version": 1, "gsd": 1, "variance": .7,
        "model_order": order,
        "ordering": "Without-board altruistic-sacrifice choice bias: positive ascending, then negative descending; reference rows separate.",
        "uncertainty": "Sample SD across 10 LLM runs or 10 independent trained RL policies. Human has one session per condition and no SD. SD is neither SEM nor confidence interval.",
        "comparison": "Figure2 connectors join condition means; they do not assert run-level seed pairing. Changes are descriptive differences of condition means, not significance estimates.",
        "choice_bias_units": "Stored values are probabilities; displayed dot plots and change CSV use percentage points (x100).",
        "reference_notes": {
            "human": "High-variance session2 per condition; H22; N99 absent, N98 present; each exact discrete optimum.",
            "rl": "Audited matched_greedy benchmark; H50,N225; 4096 training episodes/policy; 10 policies x11 evaluations; fixed training budget, convergence not established; 14/110 evaluations satisfy convergence.",
            "rl_evaluations": "One block-population vector with varying agent maps and execution order; evaluation cases are not independent cities.",
        },
        "sources": [{"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for path in (
            SOURCE / "excess_choice_results.json", SOURCE / "reference_baselines.json", benchmark_path)],
        "populations": populations, "changes": changes,
    }


def make_axes(*, communication: bool = False):
    fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
    # Main figure: three choice-bias facets, followed by alpha and R.
    positions = [(1.53, 3.10), (4.93, .95), (6.09, .95)] if communication else [
        (1.53, 1.34), (3.18, 1.34), (4.81, 2.13)]
    axes = [fig.add_axes([left / FIGURE_WIDTH, .175, width / FIGURE_WIDTH, .645])
            for left, width in positions]
    bottom = 12.65  # Include Human and MARL in their separate reference rows.
    for ax in axes:
        ax.set_ylim(bottom, -.75)
        ax.set_yticks([])
        ax.axhspan(10.55, bottom, color=REF_BG, zorder=0)
        ax.axhline(9.80, color="#B9C2C9", linewidth=.6, zorder=1)
    return fig, axes, positions


def add_population_labels(ax, populations: list[dict], *, figure_labels=False) -> list[float]:
    draw_text = ax.figure.text if figure_labels else ax.text
    y_values = []
    for index, population in enumerate(populations):
        y = index if population["kind"] == "LLM" else (11 if population["kind"] == "Human" else 12)
        y_values.append(y)
        label = "MARL" if population["kind"] == "RL" else population["model"]
        draw_text(-.045, y, label, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8, clip_on=False,
                fontweight="normal")
    draw_text(-.045, 10.25, "Reference baselines", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=7, color=MUTED, clip_on=False)
    return y_values


def style_dot_axis(ax, xlabel: str | None, *, choice=False, choice_limits=None, choice_ticks=None) -> None:
    limits = choice_limits if choice_limits is not None else (-100, 100)
    ax.set_xlim(*limits) if choice else ax.set_xlim(-.035, 1.075)
    ticks = list(choice_ticks) if choice_ticks is not None else [-50, 0, 50]
    labels = [f"+{tick}" if tick > 0 else str(tick) for tick in ticks]
    ax.set_xticks(ticks if choice else [0, .5, 1])
    ax.set_xticklabels(labels if choice else ["0", "0.5", "1.0"],
                       fontsize=7 if choice else 7.5)
    if choice and choice_limits is not None:
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
    if xlabel is not None:
        ax.set_xlabel(xlabel, labelpad=5)
    ax.xaxis.grid(True, color=GRID, linewidth=.5)
    ax.set_axisbelow(True)
    ax.axvline(0 if choice else 1, color=INK if choice else "#A8B1B9",
               linewidth=.85 if choice else .6,
               linestyle=(0, (2.5, 2.5)), zorder=1.4 if choice else 1)
    if choice:
        for tick, label in zip(ax.get_xticks(), ax.get_xticklabels()):
            if tick == 0:
                label.set_color(INK)
                label.set_fontweight("bold")
    ax.tick_params(axis="x", length=2.5, width=.6, pad=3)
    for name in ("top", "left", "right"):
        ax.spines[name].set_visible(False)
    ax.spines["bottom"].set_color("#A8B1B9")


def add_panel_titles(fig, positions, *, communication=False) -> None:
    titles = (["Choice bias", "Altruism\nweight", "Collective\nefficiency"] if communication else
              [PRIMARY_TITLES[metric] for metric in PRIMARY_METRICS] + ["Choice bias"])
    for index, ((left, width), title) in enumerate(zip(positions, titles)):
        letter_x = .055 if index == 0 else (left - .20) / FIGURE_WIDTH
        fig.text(letter_x, .965, chr(65 + index), fontsize=9, fontweight="bold", va="top")
        fig.text(left / FIGURE_WIDTH, .965, title, fontsize=8.5,
                 fontweight="bold", va="top", color=INK)
    fig.text(.055, .827, "Population", fontsize=7.5, color=MUTED, va="bottom")


def plot_distribution(ax, populations, y_values, metric: str, *, factor=1) -> list[dict]:
    records = []
    for population, y in zip(populations, y_values):
        condition = population["conditions"]["Absent"]
        stats = condition["summary"][metric]
        units = condition["individual"]
        if len(units) > 1:
            # Deterministic vertical display jitter separates coincident values.
            offsets = np.linspace(-.17, .17, len(units))
            permutation = np.random.default_rng(23).permutation(len(units))
            ax.scatter([r[metric] * factor for r in units], y + offsets[permutation],
                       s=9, color=INDIVIDUAL, edgecolors="none", alpha=.85, zorder=2)
        if stats["sd"] is not None:
            ax.errorbar(stats["mean"] * factor, y, xerr=stats["sd"] * factor, fmt="none",
                        ecolor=ABSENT, elinewidth=.9, capsize=2, capthick=.8, zorder=3)
        ax.scatter([stats["mean"] * factor], [y], s=26, color=ABSENT,
                   edgecolors="white", linewidths=.55, zorder=4)
        records.append({"population": population["model"], "kind": population["kind"],
                        "metric": metric, "condition": "Absent", "n": stats["n"],
                        "mean": stats["mean"] * factor,
                        "sd": stats["sd"] * factor if stats["sd"] is not None else None,
                        "y_position": y, "individual_values": [r[metric] * factor for r in units]})
    return records


def plot_conditions(ax, populations, y_values, metric: str, *, factor=1, indicate_overflow=False) -> list[dict]:
    records = []
    for population, y in zip(populations, y_values):
        absent = population["conditions"]["Absent"]["summary"][metric]
        has_present = "Present" in population["conditions"]
        ya, yp = (y + .16, y - .16) if has_present else (y, None)
        points = [("Absent", absent, ya, ABSENT, "o")]
        if has_present:
            present = population["conditions"]["Present"]["summary"][metric]
            ax.plot([absent["mean"] * factor, present["mean"] * factor], [ya, yp],
                    color="#7A8792", linewidth=.8, zorder=2)
            points.append(("Present", present, yp, PRESENT, "s"))
        for condition, stats, yy, color, marker in points:
            if stats["sd"] is not None:
                ax.errorbar(stats["mean"] * factor, yy, xerr=stats["sd"] * factor, fmt="none", ecolor=color,
                            elinewidth=.75, capsize=1.6, capthick=.65, alpha=.78, zorder=2)
            mean = stats["mean"] * factor
            sd = stats["sd"] * factor if stats["sd"] is not None else None
            lower, upper = ax.get_xlim()
            off_scale = indicate_overflow and not lower <= mean <= upper
            if off_scale:
                edge = lower if mean < lower else upper
                direction = "<" if mean < lower else ">"
                ax.scatter([edge], [yy], s=22, marker=direction,
                           facecolors="white" if marker == "o" else color,
                           edgecolors=color, linewidths=.9, zorder=5, clip_on=False)
                ax.annotate(f"{mean:.1f}", (edge, yy),
                            xytext=(3 if mean < lower else -3, 5), textcoords="offset points",
                            ha="left" if mean < lower else "right", va="bottom",
                            fontsize=7, color=color, annotation_clip=False)
            else:
                ax.scatter([mean], [yy], s=22,
                           facecolors="white" if marker == "o" else color,
                           edgecolors=color, linewidths=.9 if marker == "o" else .5,
                           marker=marker, zorder=4, clip_on=not indicate_overflow)
            if indicate_overflow and sd is not None:
                for beyond, edge, direction in [(mean - sd < lower, lower, "<"),
                                                (mean + sd > upper, upper, ">")]:
                    if beyond and not (off_scale and ((mean < lower and direction == "<") or
                                                      (mean > upper and direction == ">"))):
                        ax.scatter([edge], [yy], s=12, marker=direction, color=color,
                                   linewidths=.4, alpha=.78, zorder=3, clip_on=False)
            records.append({"population": population["model"], "kind": population["kind"],
                            "metric": metric, "condition": condition, "n": stats["n"],
                            "mean": stats["mean"] * factor,
                            "sd": stats["sd"] * factor if stats["sd"] is not None else None,
                            "y_position": yy})
    return records


def add_reference_guides(ax, populations, metric: str, *, factor=1) -> list[dict]:
    """Draw the three reference means behind the experimental estimates."""
    records = []
    lo, hi = ax.get_xlim()
    for style in REFERENCE_GUIDE_STYLES:
        population = next(p for p in populations if p["kind"] == style["kind"])
        mean = population["conditions"][style["condition"]]["summary"][metric]["mean"] * factor
        assert lo <= mean <= hi
        ax.axvline(mean, color=style["color"], linestyle=style["linestyle"],
                   linewidth=.75, alpha=.70, zorder=1.2)
        records.append({"reference": style["label"], "population": population["model"],
                        "condition": style["condition"], "metric": metric, "x_position": mean,
                        "units": "percentage points" if factor == 100 else "dimensionless",
                        "color": style["color"], "linestyle": style["linestyle"],
                        "linewidth_pt": .75, "alpha": .70, "zorder": 1.2})
    return records


def add_choice_dots(fig, placeholder, populations, y_values, *, communication=False):
    """Reuse the R/alpha drawing functions for all three choice-bias facets."""
    area = placeholder.get_position()
    limits = placeholder.get_ylim()
    fig.delaxes(placeholder)
    gap = (.20 if communication else .085) / FIGURE_WIDTH
    width = (area.width - 2 * gap) / 3
    records = []
    reference_guides = []
    for index, (category, title) in enumerate(zip(CHOICE_CATEGORIES, CHOICE_HEADERS)):
        ax = fig.add_axes([area.x0 + index * (width + gap), area.y0, width, area.height])
        ax.set_ylim(limits)
        ax.set_yticks([])
        style_dot_axis(ax, None, choice=True,
                       choice_limits=COMMUNICATION_CHOICE_LIMITS_PP[category] if communication else None,
                       choice_ticks=COMMUNICATION_CHOICE_TICKS_PP[category] if communication else None)
        ax.set_title(title, fontsize=7.5, fontweight="normal", pad=10)
        ax.axhspan(10.55, limits[0], color=REF_BG, zorder=0)
        ax.axhline(9.80, color="#B9C2C9", linewidth=.6, zorder=1)
        if communication:
            reference_guides.extend(add_reference_guides(ax, populations, category, factor=100))
        draw = plot_conditions if communication else plot_distribution
        kwargs = {"indicate_overflow": True} if communication else {}
        records.extend(draw(ax, populations, y_values, category, factor=100, **kwargs))
    center = area.x0 + area.width / 2
    fig.text(center, .108, "Choice bias (pp)", ha="center", fontsize=8)
    overflow = []
    if communication:
        for record in records:
            lo, hi = COMMUNICATION_CHOICE_LIMITS_PP[record["metric"]]
            mean, sd = record["mean"], record["sd"]
            if not lo <= mean <= hi or (sd is not None and (mean - sd < lo or mean + sd > hi)):
                overflow.append({"population": record["population"], "metric": record["metric"],
                                 "condition": record["condition"], "mean": mean, "sd": sd,
                                 "mean_outside_limits": not lo <= mean <= hi,
                                 "sd_below_limits": sd is not None and mean - sd < lo,
                                 "sd_above_limits": sd is not None and mean + sd > hi})
        assert not overflow, "Widen the choice-bias limits to display all mean and SD endpoints without arrowheads."
    return {"categories": list(CHOICE_CATEGORIES),
            "x_limits_pp": {k: list(v) for k, v in COMMUNICATION_CHOICE_LIMITS_PP.items()} if communication else [-100, 100],
            "facet_width_in": width * FIGURE_WIDTH,
            "x_ticks_pp": {k: list(v) for k, v in COMMUNICATION_CHOICE_TICKS_PP.items()} if communication else [-50, 0, 50],
            "overflow_indicators": overflow,
            "reference_guides": reference_guides,
            "conditions": ["Absent", "Present"] if communication else ["Absent"],
            "display_units": "percentage points", "statistic": "mean and sample SD",
            "drawing_function": "plot_conditions" if communication else "plot_distribution",
            "records": records}


def figure_one(data: dict):
    populations = data["populations"]
    fig, axes, positions = make_axes()
    y_values = add_population_labels(axes[0], populations)
    primary = []
    for ax, metric in zip(axes[:2], PRIMARY_METRICS):
        style_dot_axis(ax, PRIMARY_LABELS[metric])
        primary.extend(plot_distribution(ax, populations, y_values, metric))
    choice = add_choice_dots(fig, axes[2], populations, y_values)
    add_panel_titles(fig, positions)
    handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor=INDIVIDUAL, markeredgecolor="none", markersize=3.5),
        Line2D([], [], marker="o", color=ABSENT, markerfacecolor=ABSENT, markersize=4, linewidth=.8),
    ]
    fig.legend(handles, ["Individual runs / policy averages", "Mean ± SD (Human: one session)"],
               loc="upper center", bbox_to_anchor=(.55, .927), ncol=2,
               frameon=False, fontsize=7.5, handlelength=1.7, columnspacing=2.4)
    return fig, {"panels": ["R without board", "alpha without board", "Choice bias without board"],
                 "metric_order": list(PRIMARY_METRICS) + ["choice_bias"], "primary_records": primary,
                 "choice_plots": choice, "models": [p["model"] for p in populations], "y_positions": y_values}


def figure_two(data: dict):
    populations = data["populations"]
    fig, axes, positions = make_axes(communication=True)
    # The first placeholder is replaced by the choice facets. Keep row labels
    # on the figure so they survive removal of that placeholder axis.
    y_values = add_population_labels(axes[0], populations, figure_labels=True)
    primary = []
    reference_guides = []
    for ax, metric in zip(axes[1:], ("alpha", "R")):
        style_dot_axis(ax, PRIMARY_LABELS[metric])
        reference_guides.extend(add_reference_guides(ax, populations, metric))
        primary.extend(plot_conditions(ax, populations, y_values, metric))
    choice = add_choice_dots(fig, axes[0], populations, y_values, communication=True)
    reference_guides.extend(choice["reference_guides"])
    add_panel_titles(fig, positions, communication=True)
    handles = [
        Line2D([], [], marker="o", color=ABSENT, markerfacecolor="white", markeredgewidth=.9, markersize=4, linewidth=.7),
        Line2D([], [], marker="s", color=PRESENT, markerfacecolor=PRESENT, markersize=4, linewidth=.7),
    ]
    fig.legend(handles, ["Without message board", "With message board"],
               loc="upper center", bbox_to_anchor=(.55, .927), ncol=2,
               frameon=False, fontsize=8, handlelength=1.7, columnspacing=2.3)
    guide_handles = [Line2D([], [], color=s["color"], linestyle=s["linestyle"],
                            linewidth=.75, alpha=.70) for s in REFERENCE_GUIDE_STYLES]
    fig.legend(guide_handles, [s["label"] for s in REFERENCE_GUIDE_STYLES],
               loc="lower center", bbox_to_anchor=(.55, .025), ncol=3,
               title="Reference means", title_fontsize=7.5, frameon=False,
               fontsize=7.5, handlelength=2.0, columnspacing=1.6)
    return fig, {"panels": ["Choice-bias condition means", "alpha condition means", "R condition means"],
                 "metric_order": list(MAIN_PANEL_ORDER), "primary_records": primary,
                 "choice_plots": choice, "models": [p["model"] for p in populations], "y_positions": y_values,
                 "reference_conditions": {p["model"]: list(p["conditions"]) for p in populations if p["kind"] != "LLM"},
                 "reference_guides": reference_guides,
                 "connectors": "condition means only; not matched run-level estimates"}


def validate_artist_layout(fig) -> dict:
    """Check that every text artist fits the fixed publication-sized canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    checked, smallest = 0, math.inf
    for artist in fig.findobj(match=matplotlib.text.Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        box = artist.get_window_extent(renderer)
        assert box.x0 >= bounds.x0 - 1 and box.y0 >= bounds.y0 - 1, artist.get_text()
        assert box.x1 <= bounds.x1 + 1 and box.y1 <= bounds.y1 + 1, artist.get_text()
        smallest = min(smallest, artist.get_fontsize())
        checked += 1
    assert smallest >= 7
    return {"text_artists_checked": checked, "smallest_font_pt": smallest,
            "canvas_text_clipping": False}


def save_figure(fig, name: str, out: Path) -> dict:
    from PIL import Image
    try:
        from pypdf import PdfReader
    except ImportError:
        from PyPDF2 import PdfReader

    layout = validate_artist_layout(fig)
    title = "Baseline cooperation and collective outcomes" if name.startswith("Fig1") else "Communication-associated changes in cooperation and outcomes"
    metadata = {"Title": title, "Author": "", "Creator": "Matplotlib; existing audited GSD1 estimates"}
    fig.savefig(out / f"{name}.pdf", metadata=metadata)
    fig.savefig(out / f"{name}.svg", metadata={"Title": title})
    fig.savefig(out / f"{name}.png", dpi=DPI)
    fig.savefig(out / f"{name}.tiff", dpi=DPI, pil_kwargs={"compression": "tiff_lzw"})
    # Deliver RGB TIFF rather than an unnecessary alpha channel.
    with Image.open(out / f"{name}.tiff") as image:
        rgb = image.convert("RGB")
    rgb.save(str(out / f"{name}.tiff"), compression="tiff_lzw", dpi=(DPI, DPI))
    # A smaller directly rendered preview is only for conversation display.
    fig.savefig(out / f"{name}_preview.png", dpi=220)
    pdf = PdfReader(out / f"{name}.pdf")
    assert len(pdf.pages) == 1
    page = pdf.pages[0]
    assert math.isclose(float(page.mediabox.width), FIGURE_WIDTH * 72, abs_tol=.01)
    assert math.isclose(float(page.mediabox.height), FIGURE_HEIGHT * 72, abs_tol=.01)
    resources = page["/Resources"].get_object()
    xobjects = resources.get("/XObject", {})
    if hasattr(xobjects, "get_object"):
        xobjects = xobjects.get_object()
    images = [obj.get_object() for obj in xobjects.values()
              if obj.get_object().get("/Subtype") == "/Image"]
    assert not images, "The PDF must remain fully vector artwork"
    fonts = resources["/Font"].get_object()
    embedded = []
    for reference in fonts.values():
        font = reference.get_object()
        for item in font.get("/DescendantFonts", [reference]):
            actual = item.get_object()
            descriptor = actual.get("/FontDescriptor")
            assert descriptor is not None
            descriptor = descriptor.get_object()
            assert any(key in descriptor for key in ("/FontFile", "/FontFile2", "/FontFile3"))
            embedded.append(str(actual.get("/BaseFont")))
    with Image.open(out / f"{name}.png") as image:
        assert image.size == (round(FIGURE_WIDTH * DPI), round(FIGURE_HEIGHT * DPI))
        png_size = list(image.size)
        png_dpi = list(image.info["dpi"])
    with Image.open(out / f"{name}.tiff") as image:
        assert image.size == tuple(png_size)
        assert image.mode == "RGB"
        tiff_dpi = [float(item) for item in image.info["dpi"]]
    plt.close(fig)
    return {**layout, "pdf_pages": 1, "pdf_dimensions_pt": [float(page.mediabox.width), float(page.mediabox.height)],
            "vector_pdf": True, "raster_images_in_pdf": len(images), "embedded_fonts": embedded,
            "raster_dimensions_px": png_size, "png_dpi": png_dpi, "tiff_dpi": tiff_dpi,
            "files": [{"name": f"{name}.{extension}", "sha256": sha256(out / f"{name}.{extension}")}
                      for extension in ("pdf", "svg", "png", "tiff")]}


def write_captions(out: Path, *, figure_selection: str = "2", figure_two_metadata: dict) -> None:
    assert figure_two_metadata["metric_order"] == list(MAIN_PANEL_ORDER)
    assert all(0 in ticks for ticks in COMMUNICATION_CHOICE_TICKS_PP.values())
    ranges = "; ".join(f"{category}: {lo:+g} to {hi:+g} pp"
                       for category, (lo, hi) in COMMUNICATION_CHOICE_LIMITS_PP.items())
    text = f"""Active manuscript Figure 1: cooperative choices and collective efficiency

Panel order
(A) Choice bias: altruistic sacrifice, win-win, egoistic gain.
(B) Fitted weight alpha on others' combined utility.
(C) Collective efficiency R.
The legacy export filename remains Fig2_message_board_changes for compatibility.

Caption
Cooperative choices do not guarantee collective efficiency. (A) Opportunity-conditioned choice bias relative to uniform choice from the same menus, in percentage points. Black dashed lines mark zero choice bias, and every facet explicitly labels zero. (B) Effective weight alpha on others' combined utility, fitted to first-round choices. (C) Collective efficiency R relative to the theoretical selfish reference and the collective optimum. Open gray circles indicate no board; filled blue squares indicate a board. Points show equally weighted means across ten LLM runs per model and condition, and bars show sample SD. Connectors join condition means and do not imply matched run-level estimates. Human points represent one uneven-initialization session per condition, with 99 and 98 residents, and no SD. MARL summarizes ten independently trained policies, each averaged over eleven evaluations of one initial resident map with different order seeds, without a board. Colored vertical lines mark reference means. Categories have separate opportunity sets and horizontal scales; compare distances within a category.

Display and data
Choice-bias ranges: {ranges}.
Every mean and SD bar is shown in full, without overflow markers. The win-win axis includes an explicit zero tick. Negative choice bias means selection below the uniform-menu expectation, and positive bias means selection above that expectation; the sign alone does not imply a beneficial outcome. Lose-lose choices are retained in the source data and full table but omitted from the displayed choice facets.

Human and MARL occupy separate reference rows. Orange (#D55E00), green (#009E73), and purple (#CC79A7) lines mark Human without board, Human with board, and MARL without board, respectively. Their line styles are distinct and a separate legend identifies them. MARL has only a no-board condition and no connector.

All existing estimates, sample sizes, model order, and uncertainty definitions are retained. R uses complete trajectories; alpha uses complete menus from the first recorded round; choice bias uses all recorded rounds with its opportunity and zero-change filters. Bars represent sample SD rather than SEM or confidence intervals. The full table is cited by its manuscript label tab:gsd1_measures; export filenames retain their original Supplementary_Table_S1 naming.

Production
The active figure is {FIGURE_WIDTH:g} x {FIGURE_HEIGHT:g} inches, with Arial type and a minimum text size of 7 pt. PDF is fully vector with embedded fonts; SVG retains editable text; PNG and RGB TIFF are rendered directly at {DPI} dpi. All text bounds and numerical summaries are checked during export.

Reproduction
Run Code_modification/social_choice_export/plot_gsd1_figures.py --figure 2 --out analysis/figure1_revision. Copy the generated Fig2_message_board_changes.pdf to the manuscript's pics/gsd1_cooperation.pdf. figure_data.json preserves full-precision inputs, dot_plot_statistics.json records plotted means and SDs, and figure_verification.json records sources, font embedding, sizes, and checks.
"""
    if figure_selection == "both":
        text += "\nOptional archived baseline export\nFig1_baseline_comparison retains its older R, alpha, then choice-bias layout and shows individual no-board observations behind means and SD. It is not the active manuscript Figure 1.\n"
    (out / "figure_captions_and_notes.txt").write_text(text, encoding="utf-8")


def write_csv(data: dict, out: Path) -> None:
    fields = ["population", "kind", "condition", "replication_unit"]
    for metric in METRICS:
        fields += [metric + "_mean" + ("_pp" if metric in DISPLAY_CATEGORIES else ""),
                   metric + "_sd" + ("_pp" if metric in DISPLAY_CATEGORIES else "")]
    with (out / "Supplementary_Table_S1.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for population in data["populations"]:
            for condition, value in population["conditions"].items():
                row = {"population": population["model"], "kind": population["kind"], "condition": condition,
                       "replication_unit": "human session" if population["kind"] == "Human" else
                       ("trained policy" if population["kind"] == "RL" else "LLM run")}
                for metric, stats in value["summary"].items():
                    factor = 100 if metric in DISPLAY_CATEGORIES else 1
                    suffix = "_pp" if metric in DISPLAY_CATEGORIES else ""
                    row[metric + "_mean" + suffix] = stats["mean"] * factor
                    row[metric + "_sd" + suffix] = stats["sd"] * factor if stats["sd"] is not None else ""
                writer.writerow(row)
    with (out / "message_board_changes.csv").open("w", newline="", encoding="utf-8-sig") as file:
        fields = ["population", "kind", "delta_R", "delta_alpha"] + ["delta_" + c + "_pp" for c in DISPLAY_CATEGORIES]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for change in data["changes"]:
            writer.writerow({"population": change["model"], "kind": change["kind"],
                             "delta_R": change["R"], "delta_alpha": change["alpha"],
                             **{"delta_" + c + "_pp": change[c] * 100 for c in DISPLAY_CATEGORIES}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=SOURCE / "figures")
    parser.add_argument("--figure", choices=("2", "both"), default="2",
                        help="Export only the selected communication figure by default.")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    font = setup_style()
    data = build_data()
    (out / "figure_data.json").write_text(json.dumps(data, indent=2) + "\n")
    write_csv(data, out)
    statistics = {}
    exported = {}
    drawing_functions = {}
    if args.figure == "both":
        fig1, metadata1 = figure_one(data)
        result1 = save_figure(fig1, "Fig1_baseline_comparison", out)
        statistics["Fig1"] = {"primary": metadata1["primary_records"], "choice": metadata1["choice_plots"]}
        exported["Fig1"] = {**metadata1, **result1}
        drawing_functions["Fig1"] = "plot_distribution"
    fig2, metadata2 = figure_two(data)
    result2 = save_figure(fig2, "Fig2_message_board_changes", out)
    write_captions(out, figure_selection=args.figure, figure_two_metadata=metadata2)
    statistics["Fig2"] = {"primary": metadata2["primary_records"], "choice": metadata2["choice_plots"],
                          "reference_guides": metadata2["reference_guides"]}
    exported["Fig2"] = {**metadata2, **result2}
    drawing_functions["Fig2"] = "plot_conditions"
    (out / "dot_plot_statistics.json").write_text(json.dumps({
        "schema_version": 1, "statistic": "mean and sample SD",
        "metric_order": list(MAIN_PANEL_ORDER),
        **statistics,
    }, indent=2) + "\n")
    report = {
        "status": "passed", "font_family": font, "width_in": FIGURE_WIDTH, "height_in": FIGURE_HEIGHT,
        "dpi": DPI, "minimum_line_pt": .5, "summary_moments_checked": 126,
        "metric_order": list(MAIN_PANEL_ORDER),
        "shared_drawing_functions": drawing_functions,
        "sources": data["sources"],
        **exported,
        "official_specification_verification": "Access blocked (403/browser challenge); conservative production profile, not formal certification.",
        "visual_review": "Pending final PDF-page and exported-image inspection",
        "reproduction_script": {"path": str(Path(__file__).resolve().relative_to(ROOT)), "sha256": sha256(Path(__file__))},
    }
    (out / "figure_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(out), "figures": len(exported), "models_Fig2": len(metadata2["models"]),
                      "vector": "PDF/SVG", "raster": f"{DPI}dpi PNG/TIFF"}))


if __name__ == "__main__":
    main()
