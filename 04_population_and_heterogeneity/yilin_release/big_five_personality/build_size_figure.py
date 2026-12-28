"""Society-size figure, N = 4 to 450, four models, no persona, no board.

Sources: results/small_summary.json (N <= 20, 20 seeds), results/run_summaries.json and results/alpha_first_round.json
(N >= 45 for Qwen3-32B, o3-mini, GPT-5.6-Luna, 5 seeds), results/cuc_size_summary.json (N >= 45 for Qwen3-8B, 10 seeds).
Writes results/figures/fig_society_size.png.
"""
import json
import os
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "figures", "fig_society_size.png")
NAMES = {"qwen3-8b": "Qwen3-8B", "qwen3-32b": "Qwen3-32B", "o3-mini": "o3-mini", "gpt-5.6-luna": "GPT-5.6-Luna"}
STYLE = {"qwen3-8b": ("#2e9e6b", "o"), "qwen3-32b": ("#2f7fd8", "s"), "o3-mini": ("#c7532f", "^"), "gpt-5.6-luna": ("#7a5bbf", "D")}
SMALL = {4: "B4H2", 9: "B9H2", 8: "B4H4", 12: "B4H6", 18: "B9H4", 20: "B4H10"}
LARGE = {45: "_H10", 99: "_H22", 225: "", 450: "_H100"}
ORDER = [4, 9, 8, 12, 18, 20, 45, 99, 225, 450]  # the first two have no costly option (block capacity 2)


def load():
    small = json.load(open(os.path.join(RES, "small_summary.json"), encoding="utf-8"))
    runs = json.load(open(os.path.join(RES, "run_summaries.json"), encoding="utf-8"))
    alpha = json.load(open(os.path.join(RES, "alpha_first_round.json"), encoding="utf-8"))
    cuc = json.load(open(os.path.join(RES, "cuc_size_summary.json"), encoding="utf-8"))
    data = {m: {} for m in NAMES}
    for m in NAMES:
        for n, key in SMALL.items():
            r = small[f"{m}/{key}"]
            a = r["alpha_first"]
            ok = "alpha" in a and a.get("conflict", 0) >= 100  # alpha is reported only with enough conflict decisions
            data[m][n] = dict(poa=r["poa"], opt=r["n_opt"] / r["seeds"], alpha=a["alpha"] if ok else None, ci=a.get("alpha_ci") if ok else None)
        for n, suf in LARGE.items():
            if m == "qwen3-8b":
                r = cuc[str(n)]
                data[m][n] = dict(poa=r["poa"], opt=r["n_opt"] / r["runs"], alpha=r["alpha"], ci=r["alpha_ci"])
            else:
                name = f"no_bbs_var0.7_none{suf}"
                rs = [v for k, v in runs.items() if k.split("/")[1] == m and k.split("/")[2] == name and not v.get("n_failed")]
                p = alpha[f"{m}/{name}"]["pooled"]
                data[m][n] = dict(poa=mean(v["row"]["poa"] for v in rs), opt=mean(v["row"]["poa"] > 0.999 for v in rs),
                                  alpha=p["alpha"], ci=p["alpha_ci"])
    return data


def main():
    data = load()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.5))
    xs = range(len(ORDER))
    for k, (ax, key, ylabel) in enumerate(zip(axes, ("poa", "opt", "alpha"), ("PoA at convergence", "Share of runs reaching the optimum", r"Effective $\alpha$"))):
        for i, m in enumerate(NAMES):
            color, marker = STYLE[m]
            pts = [(x + (i - 1.5) * 0.06, data[m][n]) for x, n in zip(xs, ORDER) if data[m][n][key] is not None]
            if key == "alpha":
                ax.errorbar([p[0] for p in pts], [p[1]["alpha"] for p in pts],
                            yerr=[[max(0, p[1]["alpha"] - p[1]["ci"][0]) for p in pts], [max(0, p[1]["ci"][1] - p[1]["alpha"]) for p in pts]],
                            color=color, marker=marker, ms=5, lw=1.6, capsize=2.5, elinewidth=1, label=NAMES[m])
            else:
                ax.plot([p[0] for p in pts], [p[1][key] for p in pts], color=color, marker=marker, ms=5, lw=1.6, label=NAMES[m])
        ax.axvspan(-0.5, 1.5, color="#eef0f3", lw=0)
        ax.set_xticks(list(xs), [str(n) for n in ORDER])
        ax.set_xlim(-0.5, len(ORDER) - 0.5)
        ax.set_xlabel("Society size N")
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e8ec", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0.84, 1.01)
    axes[1].set_ylim(-0.03, 1.05)
    axes[2].set_ylim(0, 0.75)
    axes[0].text(0.5, 0.848, "no costly\noption", ha="center", va="bottom", fontsize=8, color="#6b7585")
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, facecolor="white")
    print("saved", OUT)
    for m in NAMES:
        print(m, {n: (round(v["poa"], 3), round(v["opt"], 2), None if v["alpha"] is None else round(v["alpha"], 2)) for n, v in data[m].items()})


if __name__ == "__main__":
    main()
