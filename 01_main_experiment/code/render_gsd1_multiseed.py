"""Render GSD=1 comparison tables and an optional alpha-sensitivity panel.

This is a presentation-only, offline renderer: it reads the saved summary and
does not reconstruct decisions, fit alpha, simulate trajectories, or call APIs.
Usage: python render_gsd1_multiseed.py --input gsd1_multiseed/excess_choice_results.json
Sensitivity rows only:
python render_gsd1_multiseed.py --alpha-sensitivity-summary gsd1_multiseed/alpha_upper_bound_sensitivity_summary.json --alpha-sensitivity-output tables/table_s3_alpha_sensitivity.tex
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from conditional_probability import find_font


HERE = Path(__file__).resolve().parent
CONDITIONS = ("Absent", "Present")
DISPLAY_CATEGORIES = ("altruistic", "win_win", "egoistic", "lose_lose")
CATEGORY_HEADERS = (
    ("Altruistic", "Sacrifice"),
    ("Win-Win",),
    ("Egoistic", "Gain"),
    ("Lose-Lose",),
)


def model_identity(value: str) -> str:
    """Normalize displayed model names for duplicate checks."""
    value = re.sub(r"\s*\[GSD\s*=\s*\d+\]\s*", "", value, flags=re.I)
    return re.sub(r"[^a-z0-9]", "", value.lower())


def grouped_rows(rows: list[dict], condition: str) -> list[tuple[str, list[dict]]]:
    selected = [row for row in rows if row["condition"] == condition]
    if len({model_identity(row["model"]) for row in selected}) != len(selected):
        raise ValueError(f"Duplicate model identity in {condition}")
    value = lambda row: row["categories"]["altruistic"]["mean"]
    positive = sorted((r for r in selected if value(r) is not None and value(r) > 0),
                      key=lambda r: (value(r), model_identity(r["model"])))
    negative = sorted((r for r in selected if value(r) is not None and value(r) < 0),
                      key=lambda r: (-value(r), model_identity(r["model"])))
    zero = [r for r in selected if value(r) == 0]
    missing = [r for r in selected if value(r) is None]
    return [(label, group) for label, group in [
        ("Positive Altruistic Sacrifice choice bias (ascending)", positive),
        ("Negative Altruistic Sacrifice choice bias (descending)", negative),
        ("Zero Altruistic Sacrifice choice bias", zero),
        ("Altruistic Sacrifice choice bias unavailable", missing),
    ] if group]



def paired_rows(rows: list[dict]) -> list[tuple[str, list[tuple[dict, dict]]]]:
    """Use no-board ordering and pair each model with its board-present row."""
    present = {model_identity(r["model"]): r for r in rows if r["condition"] == "Present"}
    groups = []
    for label, absent in grouped_rows(rows, "Absent"):
        label = label.replace("choice bias", "choice bias without the message board")
        groups.append((label, [(r, present[model_identity(r["model"])]) for r in absent]))
    return groups


def table_groups(payload: dict) -> list[tuple[str, list[tuple[dict, dict | None]]]]:
    """Keep reference baselines separate from the sorted LLM treatment rows."""
    groups = paired_rows(payload["summary"])
    references = payload["reference_summary"]
    human = {r["condition"]: r for r in references if r["reference_type"] == "human_session"}
    marl = next(r for r in references if r["reference_type"] == "marl_trained")
    groups.append(("Reference baselines", [(human["Absent"], human["Present"]), (marl, None)]))
    return groups


def display_name(row: dict) -> str:
    if row.get("reference_type") == "human_session":
        return "Human"
    if row.get("reference_type") == "marl_trained":
        return "RL (MARL)"
    return row["model"]


def statistics_cells(row: dict | None) -> list[dict]:
    if row is None:
        return [{"mean": None, "sd": None, "n": 0} for _ in range(6)]
    return [row["macro"]["welfare_recovery"], row["alpha_pref"]] + [
        row["categories"][key] for key in DISPLAY_CATEGORIES
    ]


def format_cell(stats: dict, *, excess: bool = False, expected_n: int | None = None) -> str:
    if stats.get("mean") is None:
        return "—"
    factor, digits = (100, 2) if excess else (1, 4)
    mean = stats["mean"] * factor
    number = f"{mean:+.{digits}f}" if excess else f"{mean:.{digits}f}"
    if stats.get("sd") is not None:
        number += " ± " + f"{stats['sd'] * factor:.{digits}f}"
    elif stats.get("n", expected_n) == 1:
        number += "*"
    if expected_n is not None and stats.get("n", expected_n) < expected_n:
        number += "†"
    return number


def validate_payload(payload: dict) -> None:
    rows = payload["summary"]
    if len(rows) != 20:
        raise ValueError(f"Expected 20 model/condition rows, found {len(rows)}")
    for condition in CONDITIONS:
        matching = [r for r in rows if r["condition"] == condition]
        if len(matching) != 10 or any(r["n"] != 10 for r in matching):
            raise ValueError(f"Expected 10 models with 10 runs each in {condition}")
        grouped_rows(rows, condition)
    if sum(row["n"] for row in rows) != 200:
        raise ValueError("Expected 200 total runs")
    if {model_identity(r["model"]) for r in rows if r["condition"] == "Absent"} != {
        model_identity(r["model"]) for r in rows if r["condition"] == "Present"
    }:
        raise ValueError("The two conditions must contain the same ten models")
    if payload.get("gsd_level") != 1 or payload.get("variance") != 0.7:
        raise ValueError("This renderer requires GSD=1 and variance=0.7")
    if any(model_identity(row["model"]) == model_identity("Qwen2.5-32B-Instruct") for row in rows):
        raise ValueError("Qwen2.5-32B-Instruct must not appear in this table")
    for row in rows:
        for stats in statistics_cells(row):
            if not {"mean", "sd", "n"}.issubset(stats):
                raise ValueError(f"Missing summary moments for {row['model']}")


def load_references(path: Path) -> list[dict]:
    """Load frozen reference summaries and verify their saved source hashes."""
    references = json.loads(path.read_text(encoding="utf-8"))
    root = HERE.parent.parent
    for source in references["sources"]:
        historical = Path(source["path"])
        if "marl_benchmark" in historical.parts:
            location = root / "03_reference_populations/reinforcement_learning" / historical
        else:
            location = HERE.parent / "results/reference_sources" / historical.name
        actual = hashlib.sha256(location.read_bytes()).hexdigest()
        if actual != source["sha256"]:
            raise ValueError(f"Reference source changed: {source['path']}")
    rows = references["summary"]
    if len(rows) != 3:
        raise ValueError("Expected two Human sessions and one trained MARL summary")
    if sorted((r["reference_type"], r["condition"], r["n"]) for r in rows) != [
        ("human_session", "Absent", 1), ("human_session", "Present", 1),
        ("marl_trained", "Absent", 10),
    ]:
        raise ValueError("Unexpected reference baseline conditions or replication units")
    for row in rows:
        for stats in statistics_cells(row):
            if not {"mean", "sd", "n"}.issubset(stats) or stats["n"] != row["n"]:
                raise ValueError(f"Invalid reference summary moments for {row['model']}")
            if stats["mean"] is None or not math.isfinite(stats["mean"]):
                raise ValueError(f"Missing or nonfinite reference mean for {row['model']}")
            if row["n"] == 1 and stats["sd"] is not None:
                raise ValueError("A single Human session cannot have between-session SD")
            if row["n"] == 10 and (stats["sd"] is None or not math.isfinite(stats["sd"]) or stats["sd"] < 0):
                raise ValueError("Trained MARL requires an across-policy sample SD")
    marl = next(r for r in rows if r["reference_type"] == "marl_trained")
    if marl["evaluation_count"] != 110 or marl["training_episodes"] != 4096:
        raise ValueError("Unexpected MARL evaluation count or training budget")
    return rows


def notes(payload: dict) -> list[str]:
    result = [
        "LLM entries are equally weighted run means ± sample SD; 10 runs per model and message-board condition.",
        "LLM rows use mean Altruistic Sacrifice choice bias without the message board: positive values ascending, then negative values descending; both conditions share this order.",
        "Reference baselines are independent of the LLM GSD treatment. Human*: one high-variance session per condition (H = 22; populations 99 without board and 98 with board); SD unavailable. LLM and RL settings use H = 50 and population 225.",
        "RL (MARL): 10 independently trained policies, 4,096 training episodes each; 11 evaluations are averaged within each policy, then mean ± sample SD across policies (110 evaluations total).",
        "RL evaluations share one block-population vector, with varying agent maps and order. Training uses a fixed budget; convergence was not established. —: RL with the message board was not evaluated.",
        "Human welfare uses each session's exact discrete optimum.",
        "Selected archive seed labels: 42–51; Qwen2.5-32B-Instruct and Qwen3-8B seed52 are excluded from this table.",
        "Welfare recovery R = (U − U_self)/(U_optimal − U_self); U_self = 0.6339745962 × U_optimal, and U is final observed welfare.",
        "Altruism weight α is fitted from complete first-round menus and choices, including stays and zero-change options; β and stay intercept γ are jointly fitted.",
        "Choice bias = opportunity-conditioned selection rate − uniform menu baseline; the four action columns in each condition use percentage points (pp).",
        "Choice bias uses all recorded rounds; migration options with either utility change within 1e-9 of zero, and decisions selecting them, are excluded; stays are retained.",
        "Each action category uses its own set of eligible opportunities and its own denominator.",
    ]
    total = payload.get("n_decisions")
    retained = payload.get("n_behavioral_decisions")
    if total is not None and retained is not None:
        result.append(f"LLM behavioral sample: {retained:,} / {total:,} recorded decisions; all 200 LLM runs have GSD = 1 and variance = 0.7.")
    if payload.get("n_historical_runs"):
        result.append(f"Sources: {payload['n_new_validated_runs']} newly validated runs and {payload['n_historical_runs']} historical imports; original seed/temperature metadata are incomplete for the imports.")
    if any(s.get("mean") is None or s.get("n", r["n"]) < r["n"]
           for r in payload["summary"] for s in statistics_cells(r)):
        result.append("†: fewer than 10 eligible LLM runs or identified fits; *: only one value, so SD is unavailable.")
    return result


def render_png(payload: dict, output: Path, font_dir: str | None = None) -> None:
    from PIL import Image, ImageDraw, ImageFont

    scale = 2
    metric_widths = [235, 235] + [205] * 4
    widths = [320] + metric_widths * 2
    margin = 32
    width = sum(widths) + margin * 2
    edges = [margin]
    for item in widths:
        edges.append(edges[-1] + item)
    centers = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
    image = Image.new("RGB", (width * scale, 1800 * scale), "white")
    draw = ImageDraw.Draw(image)
    cache = {}
    font_names = {"normal": "times.ttf", "bold": "timesbd.ttf", "italic": "timesbi.ttf"}

    def font(kind: str, size: float):
        key = kind, size
        if key not in cache:
            cache[key] = ImageFont.truetype(str(find_font(font_names[kind], font_dir)), round(size * scale))
        return cache[key]

    def text(x, y, value, *, kind="normal", size=23, anchor="mm", max_width=None, color="#171717"):
        while max_width is not None and draw.textlength(value, font=font(kind, size)) > max_width * scale:
            size -= 0.25
            if size < 15:
                raise ValueError(f"Text cannot fit legibly: {value}")
        draw.text((round(x * scale), round(y * scale)), value, font=font(kind, size), fill=color, anchor=anchor)

    def rule(y, start=None, end=None, weight=1, color="#333333"):
        draw.line((round((edges[0] if start is None else start) * scale), round(y * scale),
                   round((edges[-1] if end is None else end) * scale), round(y * scale)),
                  fill=color, width=max(1, round(weight * scale)))

    text(margin, 39, "GSD = 1: welfare recovery, altruism weight and choice bias", kind="bold", size=35, anchor="lm")
    text(margin, 81, "LLM sample: variance = 0.7   |   10 models   |   10 runs per condition   |   Human and RL reference baselines", size=25, anchor="lm", color="#555555")
    y = 123
    rule(y, weight=1.8)
    for offset, label in [(1, "Without message board"), (7, "With message board")]:
        text((edges[offset] + edges[offset + 6]) / 2, y + 27, label, kind="bold", size=29)
        rule(y + 52, edges[offset] + 8, edges[offset + 6] - 8, weight=.9)
        text(centers[offset], y + 77, "Welfare recovery", kind="bold", size=22)
        text(centers[offset + 1], y + 77, "Altruism weight", kind="bold", size=22)
        text((edges[offset + 2] + edges[offset + 6]) / 2, y + 77, "Choice bias (percentage points)", kind="bold", size=22)
        rule(y + 100, edges[offset + 2] + 8, edges[offset + 6] - 8, weight=.7)
        for column, labels in enumerate([("R",), ("α",)] + list(CATEGORY_HEADERS), offset):
            if len(labels) == 1:
                text(centers[column], y + 132, labels[0], kind="bold", size=22)
            else:
                text(centers[column], y + 121, labels[0], kind="bold", size=22)
                text(centers[column], y + 144, labels[1], kind="bold", size=22)
    text(centers[0], y + 132, "Model", kind="bold", size=22)
    y += 170
    rule(y, weight=1.1)
    for label, pairs in table_groups(payload):
        if label == "Reference baselines":
            rule(y + 2, weight=.9)
            y += 10
        text(margin + 5, y + 21, label, kind="italic", size=21, anchor="lm", color="#555555")
        y += 40
        for absent, present in pairs:
            text(edges[0] + 8, y + 23, display_name(absent), size=23, anchor="lm", max_width=widths[0] - 16)
            for offset, row in [(1, absent), (7, present)]:
                for index, stats in enumerate(statistics_cells(row)):
                    value = format_cell(stats, excess=index >= 2, expected_n=row["n"] if row else None)
                    column = offset + index
                    text(centers[column], y + 23, value, size=22, max_width=widths[column] - 12)
            y += 46
    rule(y + 4, weight=1.8)
    y += 41
    for item in notes(payload):
        current, lines = "", []
        for word in item.split():
            candidate = f"{current} {word}" if current else word
            if draw.textlength(candidate, font=font("normal", 21)) <= (width - 2 * margin) * scale:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
        for line in lines:
            text(margin, y, line, size=21, anchor="lm", color="#444444")
            y += 28
    if (y + 15) * scale > image.height:
        raise ValueError("Table notes exceed the allocated canvas")
    image = image.crop((0, 0, width * scale, round((y + 15) * scale)))
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, dpi=(300, 300))


def tex_escape(value: str) -> str:
    return "".join({"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                    "\\": r"\textbackslash{}"}.get(c, c) for c in value)


def tex_cell(stats: dict, *, excess=False, expected_n=None) -> str:
    value = format_cell(stats, excess=excess, expected_n=expected_n)
    if value == "—":
        return r"\textemdash"
    value = value.replace(" ± ", r"\,\pm\,").replace("†", r"^{\dagger}").replace("*", r"^{*}")
    return "$" + value + "$"


def render_alpha_sensitivity(summary: dict, output: Path) -> None:
    """Write rows for the existing seven-column supplementary longtable.

    Load the generated macro before opening the longtable and invoke
    \\TableSAlphaSensitivityRows inside it. The caller supplies outer rules
    and table notes. Datasets without a sensitivity summary yield an empty
    macro, so existing table layouts remain usable.
    """
    affected = [row for row in summary.get("model_summary", [])
                if row["original_cap_hits"] > 0]
    affected.sort(key=lambda row: (CONDITIONS.index(row["condition"]),
                                  model_identity(row["model"])))
    source = [r"% Generated by render_gsd1_multiseed.py from the sensitivity summary.",
              r"\newcommand{\TableSAlphaSensitivityRows}{%"]
    if affected:
        source.extend([
            r"\multicolumn{7}{@{}l}{\textbf{C. Sensitivity to the upper bound on $\alpha$}}\\*[3pt]",
            r"\textbf{Population} & \shortstack{\textbf{Message}\\\textbf{board}} & "
            r"\multicolumn{2}{c}{\shortstack{\textbf{Primary}\\$(0\leq\alpha\leq1)$}} & "
            r"\multicolumn{2}{c}{\shortstack{\textbf{Upper bound}\\\textbf{removed}}} & "
            r"\shortstack{\textbf{Estimable}\\\textbf{runs}}\\*",
            r"\midrule",
        ])
        for index, row in enumerate(affected):
            bounded = tex_cell({"mean": row["bounded_alpha_mean"],
                                "sd": row["bounded_alpha_sd"]})
            unbounded = tex_cell({"mean": row["unbounded_alpha_mean"],
                                  "sd": row["unbounded_alpha_sd"]})
            cells = [tex_escape(row["model"]),
                     "Without board" if row["condition"] == "Absent" else "With board",
                     r"\multicolumn{2}{c}{" + bounded + "}",
                     r"\multicolumn{2}{c}{" + unbounded + "}",
                     f"{row['unbounded_finite_runs']}/{row['n_runs']}"]
            ending = r"\\*" if index < len(affected) - 1 else r"\\"
            source.append(" & ".join(cells) + ending)
    source.append("}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(source) + "\n", encoding="utf-8")


def render_tex(payload: dict, output: Path) -> None:
    """Create one combined wide-page table; the native editor compiles it."""
    source = [r"""\documentclass[10pt]{article}
\usepackage[paperwidth=420mm,paperheight=9.5in,margin=0.45in,headheight=0pt,footskip=16pt]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,microtype,amsmath,amssymb}
\usepackage{booktabs,tabularx,array}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={GSD=1: Combined Message Board Comparison},pdfauthor={}}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.42}
\newcolumntype{Y}{>{\centering\arraybackslash}X}
\newcommand{\head}[2]{\shortstack{\textbf{#1}\\\textbf{#2}}}
\newcommand{\block}[1]{\addlinespace[4pt]\multicolumn{13}{@{}l}{\small\itshape #1}\\[1pt]}
\begin{document}
{\Large\bfseries GSD = 1: welfare recovery, altruism weight and choice bias}\par
{\large Without and with the message board}\hfill {\small LLM sample: variance = 0.7; 10 models; 10 runs per condition}\par
\vspace{7pt}
{\fontsize{10}{12}\selectfont
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{1.75in}*{12}{Y}@{}}
\toprule
& \multicolumn{6}{c}{\large\textbf{Without message board}} & \multicolumn{6}{c}{\large\textbf{With message board}}\\
\cmidrule(lr){2-7}\cmidrule(lr){8-13}
& \head{Welfare}{recovery} & \head{Altruism}{weight} & \multicolumn{4}{c}{\textbf{Choice bias (percentage points)}} & \head{Welfare}{recovery} & \head{Altruism}{weight} & \multicolumn{4}{c}{\textbf{Choice bias (percentage points)}}\\
\cmidrule(lr){4-7}\cmidrule(lr){10-13}
\textbf{Model} & $\boldsymbol{R}$ & $\boldsymbol{\alpha}$ & \head{Altruistic}{Sacrifice} & \textbf{Win-Win} & \head{Egoistic}{Gain} & \textbf{Lose-Lose} & $\boldsymbol{R}$ & $\boldsymbol{\alpha}$ & \head{Altruistic}{Sacrifice} & \textbf{Win-Win} & \head{Egoistic}{Gain} & \textbf{Lose-Lose}\\
\midrule
"""]
    for label, pairs in table_groups(payload):
        if label == "Reference baselines":
            source.append(r"\midrule")
        source.append(r"\block{" + tex_escape(label) + "}")
        for absent, present in pairs:
            values = [tex_escape(display_name(absent))]
            for row in (absent, present):
                values.extend(tex_cell(stats, excess=i >= 2, expected_n=row["n"] if row else None)
                              for i, stats in enumerate(statistics_cells(row)))
            source.append(" & ".join(values) + r"\\")
    source.extend([
        r"\bottomrule",
        r"\end{tabularx}}",
        r"\par\vspace{9pt}",
        r"{\fontsize{8.6}{11.2}\selectfont",
        r"\textbf{Reading the table.} LLM entries are equally weighted run means $\pm$ sample SD. $R$ and $\alpha$ are dimensionless; choice bias is expressed in percentage points. Each model occupies one row, with the two message-board conditions shown side by side. LLM rows are grouped by mean Altruistic Sacrifice choice bias without the message board: positive values ascending, followed by negative values descending. Both conditions share this row order.\par",
        r"\textbf{Reference baselines.} These are independent of the LLM GSD treatment. Human ($*$): one high-variance session per condition, capacity $H=22$, with populations 99 without the message board and 98 with it (LLM and RL: $H=50$, population 225). Entries are point estimates; between-session SD is unavailable. Welfare is normalized by each session's exact discrete optimum. RL (MARL): ten independently trained policies, with 4,096 training episodes per policy; eleven evaluation statistics are averaged within each policy, then the mean and sample SD are computed across policies (110 evaluations total). Evaluation cases share one block-population vector, with varying agent maps and order. Training uses a fixed budget; convergence was not established. \textemdash: RL with the message board was not evaluated.\par",
        r"\textbf{Welfare recovery.} $R=(U-U^{\mathrm{self}})/(U^{\mathrm{optimal}}-U^{\mathrm{self}})$, with $U^{\mathrm{self}}=sU^{\mathrm{optimal}}$ and $s=1/(1+\sqrt{1/3})\simeq0.6339745962$ (Grauwin et al., 2009, Table 1). $R=0$ matches the selfish reference and $R=1$ reaches the social optimum. Macro outcomes use the recorded convergence endpoint, or the last recorded step if unavailable.\par",
        r"\textbf{Altruism weight.} $\alpha\in[0,1]$ is the fitted weight on others' aggregate utility relative to own utility. It is estimated on the first recorded round using complete original menus and choices, including stays, zero-change migrations, and numerical payoff changes, jointly with response sensitivity $\beta$ and a stay intercept $\gamma$.\par",
        r"\textbf{Choice bias.} The opportunity-conditioned selection rate minus a uniform baseline on the same observed states. Baseline probability is category destinations divided by strict nonzero destinations plus one stay option. Choice bias uses all recorded rounds; migration options with either utility change within $10^{-9}$ of zero, and decisions selecting them, are excluded. Stays are retained and count as nonselection whenever the category is available. Each category uses its own opportunity set and denominator.\par",
    ])
    if any(s.get("mean") is None or s.get("n", r["n"]) < r["n"]
           for r in payload["summary"] for s in statistics_cells(r)):
        source.append(r"$\dagger$: fewer than ten eligible LLM runs or identified fits.\par")
    source.append(rf"\textbf{{LLM scope.}} 200 runs (10 models $\times$ 2 conditions $\times$ 10 runs), all GSD = 1 and variance = 0.7. Selected archive seed labels: 42--51. Qwen2.5-32B-Instruct and Qwen3-8B seed52 are excluded. LLM behavioral sample: {payload['n_behavioral_decisions']:,} / {payload['n_decisions']:,} recorded decisions.\par")
    source.append(rf"\textbf{{Source records.}} {payload['n_new_validated_runs']} newly validated runs and {payload['n_historical_runs']} historical imports. Original seed and temperature metadata are incomplete for the imports; their archived labels are retained.\par")
    source.extend(["}", r"\end{document}"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(source) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE.parent / "results" / "excess_choice_results.json")
    parser.add_argument("--out", type=Path, help="Output directory; default is the input directory")
    parser.add_argument("--font-dir")
    parser.add_argument("--references", type=Path, default=HERE.parent / "results" / "reference_baselines.json",
                        help="Frozen Human and trained MARL reference summaries")
    parser.add_argument("--png-only", action="store_true", help="Do not author a LaTeX source")
    parser.add_argument("--alpha-sensitivity-summary", type=Path,
                        help="Render only the seven-column sensitivity-panel macro from this JSON")
    parser.add_argument("--alpha-sensitivity-output", type=Path,
                        help="Destination for the sensitivity-panel LaTeX macro")
    args = parser.parse_args()
    if args.alpha_sensitivity_summary or args.alpha_sensitivity_output:
        if not (args.alpha_sensitivity_summary and args.alpha_sensitivity_output):
            parser.error("Sensitivity rendering requires both --alpha-sensitivity-summary and --alpha-sensitivity-output")
        summary = json.loads(args.alpha_sensitivity_summary.read_text(encoding="utf-8"))
        render_alpha_sensitivity(summary, args.alpha_sensitivity_output)
        print(f"Rendered sensitivity panel in {args.alpha_sensitivity_output}")
        return
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    validate_payload(payload)
    payload["reference_summary"] = load_references(args.references)
    out = args.out or args.input.parent
    render_png(payload, out / "gsd1_measures.png", args.font_dir)
    if not args.png_only:
        render_tex(payload, out / "gsd1_measures.tex")
    print(f"Rendered combined GSD=1 table in {out}")


if __name__ == "__main__":
    main()
