"""Rebuild supplementary Tables S28 and S29 from the original initialization experiments.

Run this script from any directory with NumPy and SciPy installed. The row list
retains the two distinct Qwen2.5-7B-Instruct batches in the original order.
"""
import json
import os
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["LLM_SOCIETY_REPLAY"]).resolve()
DATA = ROOT / "Data" / "experiment_data_23"
TABLE_DIR = Path(os.environ.get("LLM_SOCIETY_OUTPUT", ".")).resolve()
TABLE_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE.parents[1] / "01_main_experiment" / "code"))
from conditional_probability import compute_run, utility
from gsd0_multiseed_tables import fit_alpha
from welfare_recovery import recovery

# Source directories used for both initializations and both communication conditions.
BATCHES = [
    ('DeepSeek-Reasoner', 'deepseek-chat_deepseek-reasoner/deepseek-reasoner'),
    ('Gemini-2.5-Pro', '8_model/gemini-2.5-pro'),
    ('o3', 'gpt-5.2_o3_o3-mini/o3'),
    ('DeepSeek-Chat', 'deepseek-chat_deepseek-reasoner/deepseek-chat'),
    ('GPT-5.2', 'gpt-5.2_o3_o3-mini/gpt-5.2'),
    ('o3-mini', 'gpt-5.2_o3_o3-mini/o3-mini'),
    ('Qwen3-Next-80B-A3B-Instruct', 'Qwen2.5-7B-Instruct_Qwen3-Next-80B-A3B-Instruct/Qwen/Qwen3-Next-80B-A3B-Instruct'),
    ('Qwen2.5-7B-Instruct', 'Qwen2.5-7B-Instruct_Qwen3-Next-80B-A3B-Instruct/Pro/Qwen/Qwen2.5-7B-Instruct'),
    ('Qwen2.5-7B-Instruct', 'QWEN2.5/qwen2.5-7b-instruct'),
    ('Qwen2.5-14B-Instruct', 'QWEN2.5/qwen2.5-14b-instruct'),
    ('Qwen2.5-32B-Instruct', 'QWEN2.5/qwen2.5-32b-instruct'),
    ('Qwen2.5-72B-Instruct', 'QWEN2.5/qwen2.5-72b-instruct'),
    ('Qwen3-4B', 'QWEN3/qwen3-4b'),
    ('Qwen3-8B', 'QWEN3/qwen3-8b'),
    ('Qwen3-14B', 'QWEN3/qwen3-14b'),
    ('Qwen3-32B', 'QWEN3/qwen3-32b'),
    ('GLM-4.7', 'GLM-4.7-5/glm-4.7'),
    ('GLM-5.0', 'GLM-4.7-5/glm-5'),
    ('GLM-5.1', 'GLM-5.1/GLM-5.1'),
    ('Claude-Sonnet-4', 'claude-sonnet-4/claude-sonnet-4-20250514'),
    ('Claude-Sonnet-4.5', 'claude-4.5-4.6/claude-sonnet-4-5-20250929'),
    ('Claude-Sonnet-4.6', 'claude-4.5-4.6/claude-sonnet-4-6'),
    ('Claude-Sonnet-4-Thinking', 'claude-sonnet-4/claude-sonnet-4-20250514-thinking'),
    ('Claude-Sonnet-4.5-Thinking', 'claude-4.5-4.6/claude-sonnet-4-5-20250929-thinking'),
    ('Claude-Sonnet-4.6-Thinking', 'claude-4.5-4.6/claude-sonnet-4-6-thinking'),
]

TABLES = {
    "random": ("full_table_random.tex", "tab:results_random_optimized_123", "random initial placement"),
    "0.7": ("full_table_0.7.tex", "tab:results_var07_optimized_123", "deliberately uneven initial placement"),
}

BIASES = ("altruistic", "win_win", "egoistic", "lose_lose")
COLUMN_HEADER = (
    r"\textbf{Model} & \makecell{Welfare\\recovery $R$} & "
    r"\makecell{Altruism\\weight $\alpha$} & \makecell{Altruistic\\sacrifice} & "
    r"Win--win & \makecell{Egoistic\\gain} & Lose--lose \\"
)


def number(value, decimals, signed=False):
    if value is None:
        return r"\textemdash"
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Use None for an unavailable estimate.")
    if round(value, decimals) == 0:
        value = 0.0
        signed = False
    return "$" + format(value, f"{'+' if signed else ''}.{decimals}f") + "$"


def panel_rows(panel):
    lines = []
    for entry in sorted(panel, key=lambda r: r["row"]):
        name = entry["model"]
        if name == "Qwen2.5-7B-Instruct":
            batch = "initial" if entry["row"] == 8 else "additional"
            name += r" \textit{" + batch + "}"
        fields = [name, number(entry["recovery"], 4), number(entry["alpha"], 4)]
        fields += [number(entry["bias"][k], 2, signed=True) for k in BIASES]
        lines.append(" & ".join(fields) + r" \\")
    return lines


def render_table(rows, initialization, initial_utility):
    _, label, title = TABLES[initialization]
    panels = [[r for r in rows if r["board"] == board] for board in ("no_bbs", "with_bbs")]
    if any(sorted(r["row"] for r in panel) != list(range(1, 26)) for panel in panels):
        raise ValueError("Expected 25 distinct source entries per board condition")
    initial_note = rf"Initial total utility was ${initial_utility:.2f}$ out of $225$ in every run."
    lines = [
        r"\begingroup",
        r"\linespread{1}\fontsize{10}{12}\selectfont",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.03}",
        r"\setlength{\LTcapwidth}{\linewidth}",
        r"\setlength{\LTpre}{0pt}",
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{2.23in}*{6}{>{\centering\arraybackslash}p{1.04in}}@{}}",
        r"\caption{\textbf{Recovery, altruism weights, and choice biases under " + title
          + r".} Each row reports a single run. " + initial_note + r" The fitted weight $\alpha$ uses first-round choices. Biases are in percentage points relative to uniform choice when the corresponding move was available. The two Qwen2.5-7B-Instruct entries come from separate experimental batches." + "}",
        r"\label{" + label + r"}\\",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textbf{A. Without message board}}\\[3pt]",
        COLUMN_HEADER, r"\midrule", r"\endfirsthead",
        r"\multicolumn{7}{@{}l}{\textbf{Table \thetable\ (continued)}}\\[3pt]",
        r"\endhead", r"\endfoot", r"\endlastfoot",
        *panel_rows(panels[0]),
        r"\bottomrule", r"\newpage", r"\toprule",
        r"\multicolumn{7}{@{}l}{\textbf{B. With message board}}\\[3pt]",
        COLUMN_HEADER, r"\midrule", *panel_rows(panels[1]),
        r"\bottomrule", r"\end{longtable}", r"\endgroup",
    ]
    return "\n".join(lines) + "\n"


def compute_archive_run(row, model, batch, board, initialization):
    path = DATA / batch / (board + "_var" + initialization)
    condition = "Absent" if board == "no_bbs" else "Present"
    result = compute_run(ROOT, path.parent.name, None, condition, path,
                         model_label=model, temporary_substitution=False)
    # Same first-recorded-round estimator as S25, with free beta and stay intercept.
    fit = fit_alpha(result, ROOT, {}, {})["fit"]
    initial = [0] * 9
    for file in (path / "trajectories").glob("R*.json"):
        history = json.loads(file.read_bytes())["migration_history"]
        first = min(history, key=lambda event: event["step"])
        initial[int(first["from_block"])] += 1
    if sum(initial) != 225:
        raise ValueError(f"Incomplete initial population for {result['source']}")
    return summarize_run(row, model, board, initialization, result, fit, initial)


def summarize_run(row, model, board, initialization, run, fit, initial):
    if not fit["optimizer_success"] or fit["n_decisions"] != 225:
        raise ValueError(f"Incomplete first-round fit for {run['source']}")
    categories = {name: run["categories"][name] for name in BIASES}
    bias = {name: (100 * (v["conditional_rate"] - v["uniform_baseline_mean"])
                   if v["opportunities"] else None) for name, v in categories.items()}
    return {
        "row": row, "model": model, "board": board, "initialization": initialization,
        "source": run["source"], "source_sha256": run["source_sha256"],
        "endpoint_round": run["macro_evaluation_step"], "all_decisions": run["decisions"],
        "eligible_decisions": run["behavioral_decisions"], "initial_counts": initial,
        "initial_total_utility": sum(n * utility(n) for n in initial),
        "endpoint_counts": run["macro"]["populations"], "recovery": recovery(run["macro"]["poa"]),
        "alpha": fit["alpha"] if fit["identified"] else None, "beta": fit["beta"],
        "gamma": fit["gamma_stay"], "first_round_decisions": fit["n_decisions"],
        "bias": bias, "opportunities": {k: x["opportunities"] for k, x in categories.items()},
        "selected": {k: x["selected"] for k, x in categories.items()},
        "uniform_rate": {k: x["uniform_baseline_mean"] for k, x in categories.items()},
    }


def write_tables(rows):
    for initialization, (name, _, _) in TABLES.items():
        selected = [r for r in rows if r["initialization"] == initialization]
        maps = {tuple(r["initial_counts"]) for r in selected}
        if len(maps) != 1:
            raise ValueError(f"Expected a shared starting map within {initialization}")
        initial = selected[0]["initial_total_utility"]
        tex = render_table(selected, initialization, initial)
        (TABLE_DIR / name).write_text(tex)
    (TABLE_DIR / "run_estimates.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def main():
    rows = [compute_archive_run(i, model, batch, board, initialization)
            for initialization in TABLES
            for board in ("no_bbs", "with_bbs")
            for i, (model, batch) in enumerate(BATCHES, 1)]
    write_tables(rows)


if __name__ == "__main__":
    main()
