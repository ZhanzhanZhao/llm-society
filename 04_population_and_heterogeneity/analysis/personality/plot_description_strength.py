"""Figure S12. The public panel A shows aggregate human boxplots only."""
from pathlib import Path
import csv
import json
from statistics import mean, stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from human_boxplots import GROUPS, TRAITS, load_summary

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
release = ROOT / "yilin_release"
T = json.loads((release / "big_five_personality/results/paper_tables.json").read_text())


def main_baselines(models):
    """Use the same 225-resident main runs as Figure 3 and Table S20 (seeds 42–46)."""
    ledger = HERE.parent / "figure3_current/figure3_runs.csv"
    groups = {model: {} for model in models}
    seeds = {42, 43, 44, 45, 46}
    with ledger.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            model, seed = row["model"], int(row["seed"])
            if model not in groups or int(row["population"]) != 225 or seed not in seeds:
                continue
            expected = f"Data/gsd1_experiment_runs/seed{seed}/{model}/no_bbs_var0.7"
            if row["run_id"] != expected or seed in groups[model]:
                raise ValueError(f"Unexpected baseline record for {model}, seed {seed}")
            groups[model][seed] = row

    def summary(records, key):
        values = [float(row[key]) for row in records]
        return {"mean": mean(values), "sd": stdev(values), "n": len(values)}

    baselines = {}
    for model, by_seed in groups.items():
        if set(by_seed) != seeds:
            raise ValueError(f"Incomplete no-description baseline for {model}")
        records = list(by_seed.values())
        baselines[model] = {
            "runs": len(records),
            "optimal": sum(json.loads(row["final_blocks"]) == [25] * 9 for row in records),
            "R": summary(records, "recovery_R"),
            "bias": {"altruistic": summary(records, "sacrifice_bias_pp")},
            "alpha": summary(records, "main_alpha"),
        }
    return baselines


def save(fig, name):
    out = ROOT / "reproduced_figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / (name + ".pdf"), dpi=220, bbox_inches="tight")
    plt.close(fig)


plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})

NAME = {"qwen3-8b": "Qwen3-8B", "gemini-2.5-pro": "Gemini-2.5-Pro", "deepseek-reasoner": "DeepSeek-Reasoner",
        "gpt-5.6-terra": "GPT-5.6-Terra", "glm-4.7": "GLM-4.7", "claude-opus-4-6": "Claude-Opus-4.6", "o3-mini": "o3-mini",
        "qwen3-32b": "Qwen3-32B", "gpt-5.6-luna": "GPT-5.6-Luna", "claude-sonnet-4-6": "Claude-Sonnet-4.6"}

TUNED = ["gpt-5.6-terra", "gpt-5.6-luna", "glm-4.7", "claude-sonnet-4-6", "o3-mini", "qwen3-32b", "claude-opus-4-6"]

TRAIT = {m: ("curious" if m == "qwen3-32b" else "warm") for m in TUNED}

COL = {"qwen3-8b": "#1b7837", "gemini-2.5-pro": "#5aae61", "deepseek-reasoner": "#a6dba0", "gpt-5.6-terra": "#fdb863",
       "glm-4.7": "#e08214", "claude-opus-4-6": "#b35806", "o3-mini": "#8073ac", "qwen3-32b": "#542788",
       "gpt-5.6-luna": "#d6604d", "claude-sonnet-4-6": "#67001f"}

def title(ax, s):
    ax.set_title(s, loc="left", fontweight="bold", fontsize=13 if len(s) < 6 else 11.5)

def profiles_figure():
    human = load_summary()
    for model, baseline in main_baselines(TUNED).items():
        T["persona"][model]["none"] = baseline
    labs = ["none", "somewhat", "quite", "very"]
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.42, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    traits = TRAITS
    for k, (cond, c) in enumerate(zip(GROUPS, ("#9e9e9e", "#1565c0"))):
        pos = np.arange(len(traits)) * 3 + k
        data = [human[cond]["boxes"][t] for t in traits]
        bp = ax.bxp(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set(facecolor=c, alpha=0.35)
        for med in bp["medians"]:
            med.set(color="k")
    ax.set_xticks(np.arange(len(traits)) * 3 + 0.5)
    ax.set_xticklabels(traits)
    ax.set_ylabel("Score (1 to 6)")
    ax.set_ylim(0.8, 6.2)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#9e9e9e", alpha=0.5), plt.Rectangle((0, 0), 1, 1, color="#1565c0", alpha=0.5)],
              labels=[f"{label} ($n$ = {human[group]['n']})" for label, group in zip(("No board", "Board"), GROUPS)], frameon=False, fontsize=10, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    title(ax, "A")
    for k, (key, ylab, ylim) in enumerate((("R", "Recovery ratio $R$", (0.53, 1.06)),
                                          ("bias", "Altruistic-sacrifice bias (pp)", (-30, 52)),
                                          ("alpha", r"Weight on others' utility $\alpha$", (0.1, 1.15)))):
        ax = fig.add_subplot(gs[1, k])
        x = np.arange(4)
        for m in TUNED:
            cells = [T["persona"][m][l] for l in labs]
            d = [c["R"] if key == "R" else c["bias"]["altruistic"] if key == "bias" else c["alpha"] for c in cells]
            mu, sd = np.array([v["mean"] for v in d]), np.array([v["sd"] for v in d])
            ax.errorbar(x + (TUNED.index(m) - 3) * 0.04, mu, yerr=sd, color=COL[m], marker="o", ms=4.5, lw=1.6, capsize=2,
                        label=f"{NAME[m]} ({TRAIT[m]})")
        ax.set_xticks(x)
        ax.set_xticklabels(labs)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        ax.set_xlabel("Description strength")
        if key == "bias":
            ax.axhline(0, color="grey", lw=0.8)
        title(ax, "BCD"[k])
        if k == 2:
            ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "sa_fig_profiles")

if __name__ == "__main__":
    profiles_figure()
