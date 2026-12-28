"""Render Figures S10 and S11. Use --rebuild to replay archived LLM outcomes."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from zipfile import ZipFile


from size_data import ARCHIVE, ADDITIONAL_LOGS, RESULTS, POSITIVE
from main_replay import main_runs

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / "reproduced_figures"
NAMES = {
    "gemini-2.5-pro": "Gemini-2.5-Pro", "qwen3-8b": "Qwen3-8B", "deepseek-reasoner": "DeepSeek-Reasoner",
    "glm-4.7": "GLM-4.7", "gpt-5.6-terra": "GPT-5.6-Terra", "qwen3-32b": "Qwen3-32B",
    "o3-mini": "o3-mini", "claude-sonnet-4-6": "Claude-Sonnet-4.6", "claude-opus-4-6": "Claude-Opus-4.6",
    "gpt-5.6-luna": "GPT-5.6-Luna",
}
SMALL = (8, 18)
LARGE = (45, 99, 225)
FITTED = (99, 225)
PHASE = (8, 12, 18, 20, 45, 99, 225)
CONDITIONS = {"none_B4H4": 8, "none_B9H4": 18, "none_H10": 45, "none_H22": 99}


def run_counts(rounds, n):
    first = rounds[0]["actions"][0]["density_before"]
    capacity = 2 * n // len(first)
    utility = [min(4 * k, 3 * capacity - 2 * k) for k in range(capacity + 1)]
    if min(first) <= 0:
        raise ValueError("The vacancy comparison assumes every block starts occupied")
    counts = Counter(runs=1)
    for turn in rounds:
        for action in turn["actions"]:
            src = int(action["from"].split()[0])
            dst = int(action["move"].split()[0])
            if src == dst:
                continue
            densities = action["density_before"]
            source_count = round(densities[src] * capacity)
            dest_count = round(densities[dst] * capacity)
            counts["empty_events"] += source_count == 1
            counts["refilled"] += dest_count == 0
            counts["fill_costly"] += 2 * dest_count < capacity and utility[dest_count + 1] < utility[source_count]
    counts["emptied_runs"] = int(counts["empty_events"] > 0)
    final = rounds[-1]["actions"][-1]["density_after"]
    counts["optimal"] = int(all(d == 0.5 for d in final))
    return counts


def replay():
    cells = defaultdict(Counter)
    with ZipFile(ARCHIVE) as source, ZipFile(ADDITIONAL_LOGS) as extra:
        def result(name):
            return json.loads(source.read(RESULTS + name + ".json"))

        runs = {}
        for host in ("mini", "macbook"):
            for row in result("paper_metrics_" + host):
                n = CONDITIONS.get(row["name"][len("no_bbs_var0.7_"):])
                model = row["model"]
                if model.lower().startswith("qwen3-8b"):
                    model = "qwen3-8b"
                if n is None or model not in NAMES:
                    continue
                if n >= 45 and model == "qwen3-8b" and row["source"] != "cuc_check":
                    continue
                runs[model, n, row["seed"]] = row
        for (model, n, _), row in runs.items():
            path = "/".join(row[k] for k in ("source", "seed", "model", "name")) + "/step_log.json"
            data = source.read(RESULTS + path) if RESULTS + path in source.NameToInfo else extra.read("results/" + path)
            cells[model, n].update(run_counts(json.loads(data), n))
        reference = result("trap_summary")
        for model in NAMES:
            for n in (*SMALL, 45, 99):
                observed = cells[model, n]
                if not observed or any(reference[model][str(n)][k] != v for k, v in observed.items()):
                    raise ValueError(f"Reconstruction disagrees with archived summaries for {model}, N={n}")
        phase = [r for r in result("logit_phase") if r["N"] in PHASE]
    for row, run, _ in main_runs():
        cells[row["model"], 225].update(
            runs=1, empty_events=run.empty_events, refilled=run.refilled,
            fill_costly=run.costly_entries, emptied_runs=int(run.empty_events > 0),
            optimal=int(all(k == 25 for k in run.final)))
    if any(cells[m,225]["runs"] != 5 for m in NAMES):
        raise ValueError("Expected five main-experiment runs per model")
    return cells, phase


def load_data(rebuild=False):
    records = HERE / "s10_observed.csv"
    phasefile = HERE / "s11_phase.json"
    if rebuild:
        cells, phase = replay()
        keys = ["runs", "empty_events", "refilled", "fill_costly", "emptied_runs", "optimal"]
        with records.open("w", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["model", "population", *keys])
            for model in NAMES:
                for n in SMALL + LARGE:
                    writer.writerow([model, n, *[cells[model,n][k] for k in keys]])
        phasefile.write_text(json.dumps(phase, indent=2) + "\n")
    with records.open(newline="") as f:
        cells = {}
        for row in csv.DictReader(f):
            key = row.pop("model"), int(row.pop("population"))
            cells[key] = Counter({k:int(v) for k,v in row.items()})
    phase = json.loads(phasefile.read_bytes())
    rules = json.loads((HERE / "fitted_rules_225.json").read_bytes())
    return cells, rules, phase


def pooled(cells, model, sizes):
    return sum((cells[model, n] for n in sizes), Counter())


def vacancy_figure(cells, fitted):
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import spearmanr
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 4.9),
                                  gridspec_kw={"width_ratios": [1.1, 1.18, 1.2], "wspace": 0.6})
    y = np.arange(len(NAMES))[::-1]
    xs, ys = [], []
    label_heights = {"gpt-5.6-luna": 1.082, "claude-opus-4-6": 1.002,
                     "claude-sonnet-4-6": 0.92, "o3-mini": 0.84}
    for yi, (model, name) in zip(y, NAMES.items()):
        color = "#2e7d32" if model in POSITIVE else "#c62828"
        for sizes, dy, opacity in ((SMALL, 0.2, 0.45), (LARGE, -0.2, 1)):
            pool = pooled(cells, model, sizes)
            events = pool["empty_events"]
            fraction = pool["refilled"] / events if events else 0
            if events:
                a.barh(yi + dy, fraction, 0.38, color=color, alpha=opacity)
            a.text(fraction + 0.025, yi + dy, f"{pool['refilled']}/{events}", va="center", fontsize=9)
        pool = pooled(cells, model, LARGE)
        x, yy = pool["fill_costly"] / pool["runs"], pool["emptied_runs"] / pool["runs"]
        xs.append(x)
        ys.append(yy)
        b.scatter(x, yy, color=color, s=50, zorder=3)
        if model in label_heights:
            b.annotate(name, (x, yy), (10, label_heights[model]), va="center", fontsize=9,
                       arrowprops={"arrowstyle": "-", "color": "#999", "lw": 0.65})
        else:
            left = model == "glm-4.7"
            b.annotate(name, (x, yy), (-4 if left else 4, 5), textcoords="offset points",
                       ha="right" if left else "left", fontsize=9)
        pool = pooled(cells, model, FITTED)
        llm = pool["optimal"] / pool["runs"]
        simulations = [fitted[model]["cells"][str(n)] for n in FITTED]
        rule = sum(round(v["opt"] * v["reps"]) for v in simulations) / sum(v["reps"] for v in simulations)
        c.plot([rule, llm], [yi, yi], color="#999", lw=1.5, zorder=1)
        c.scatter(rule, yi, facecolor="white", edgecolor=color, s=55, lw=1.6, zorder=2)
        c.scatter(llm, yi, color=color, s=48, zorder=3)
    a.set_yticks(y)
    a.set_yticklabels(list(NAMES.values()))
    a.set_xlim(0, 1.3)
    a.set_xlabel("Share of emptied blocks later refilled")
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="grey", alpha=alpha) for alpha in (0.45, 1)],
             labels=["$N$ = 8, 18", "$N$ = 45, 99, 225"], fontsize=9, loc="lower right", frameon=False)
    rho, pvalue = spearmanr(xs, ys)
    b.text(0.03, 0.04, f"$N$ = 45, 99, 225\nSpearman $\\rho$ = {rho:.2f}", transform=b.transAxes, fontsize=10)
    b.set_xlim(0, 19)
    b.set_ylim(-0.05, 1.14)
    b.set_xlabel("Costly entries into underpopulated blocks per run")
    b.set_ylabel("Share of runs in which a block emptied")
    c.set_yticks(y)
    c.set_yticklabels(list(NAMES.values()))
    c.set_xlim(-0.04, 1.04)
    c.set_xlabel("Share of runs reaching the optimum ($N$ = 99, 225)")
    c.scatter([], [], color="grey", s=45, label="LLM society")
    c.scatter([], [], facecolor="white", edgecolor="grey", s=45, lw=1.6, label=r"Rule agents, fitted $(\alpha,\beta,\gamma)$")
    c.legend(frameon=False, fontsize=9, loc="lower right")
    for ax, letter in zip((a, b, c), "ABC"):
        ax.set_title(letter, loc="left", fontweight="bold")
    fig.savefig(PROJECT / "sa_fig_empty_block.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Panel B: Spearman rho={rho:.8f}, p={pvalue:.8f}")


def phase_figure(results):
    import matplotlib.pyplot as plt
    import numpy as np
    cells = {(r["N"], r["beta"], r["alpha"]): r["opt"] for r in results if r["N"] in PHASE}
    alphas = sorted({alpha for _, _, alpha in cells})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, beta, panel in zip(axes, (15, 50), "AB"):
        values = np.array([[cells[n, beta, alpha] for n in PHASE] for alpha in alphas])
        image = ax.imshow(values, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        ax.contour(values, levels=[0.5], colors="black", linewidths=1.2)
        ax.set_xticks(range(len(PHASE)))
        ax.set_xticklabels(PHASE)
        ax.set_yticks(range(0, len(alphas), 2))
        ax.set_yticklabels([f"{alpha:.1f}" for alpha in alphas[::2]])
        ax.set_xlabel("Population $N$")
        ax.set_ylabel(r"Altruism weight $\alpha$")
        ax.set_title(rf"{panel}   $\beta$ = {beta}", loc="left", fontweight="bold")
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02, label="Share of runs reaching the optimum")
    fig.savefig(PROJECT / "sa_figS_rule_phase.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Replay decision logs for all observed cells")
    parser.add_argument("--output", type=Path, default=PROJECT)
    args = parser.parse_args()
    PROJECT = args.output
    PROJECT.mkdir(exist_ok=True, parents=True)
    data, rules, phase = load_data(args.rebuild)
    vacancy_figure(data, rules)
    phase_figure(phase)
