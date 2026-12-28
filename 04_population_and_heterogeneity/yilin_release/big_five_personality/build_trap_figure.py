"""Figure for the empty-block analysis and the logit rule-agent simulation -> results/figures/fig_empty_block.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size': 13})
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
ORDER = ["gemini-2.5-pro", "qwen3-8b", "deepseek-reasoner", "glm-4.7", "gpt-5.6-terra", "qwen3-32b", "o3-mini",
         "claude-sonnet-4-6", "claude-opus-4-6", "gpt-5.6-luna"]
NAME = {"qwen3-8b": "Qwen3-8B", "gemini-2.5-pro": "Gemini-2.5-Pro", "deepseek-reasoner": "DeepSeek-Reasoner",
        "gpt-5.6-terra": "GPT-5.6-Terra", "glm-4.7": "GLM-4.7", "claude-opus-4-6": "Claude-Opus-4.6", "o3-mini": "o3-mini",
        "qwen3-32b": "Qwen3-32B", "gpt-5.6-luna": "GPT-5.6-Luna", "claude-sonnet-4-6": "Claude-Sonnet-4.6"}
ALTRUISTIC = {"qwen3-8b", "gemini-2.5-pro", "deepseek-reasoner"}
LARGE, SMALL = ("45", "99", "225", "450"), ("8", "18")

S = json.load(open(os.path.join(RES, "trap_summary.json")))
L = json.load(open(os.path.join(RES, "logit_models.json")))
T = json.load(open(os.path.join(RES, "final_size_table.json")))
P = json.load(open(os.path.join(RES, "logit_phase.json")))


def pooled(m, Ns, key):
    return sum(S[m][N][key] for N in Ns)


rows = {}
for m in ORDER:
    R = pooled(m, LARGE, "runs")
    rows[m] = dict(emptied=pooled(m, LARGE, "emptied_runs") / R, costly_fills=pooled(m, LARGE, "fill_costly") / R,
                   refill_small=pooled(m, SMALL, "refilled"), events_small=pooled(m, SMALL, "empty_events"),
                   refill_large=pooled(m, LARGE, "refilled"), events_large=pooled(m, LARGE, "empty_events"))
rho = spearmanr([rows[m]["costly_fills"] for m in ORDER], [rows[m]["emptied"] for m in ORDER])
json.dump(dict(rows=rows, spearman_fills_vs_emptied=[rho.statistic, rho.pvalue]),
          open(os.path.join(RES, "trap_figure_data.json"), "w"), indent=1)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1.25]))
col = ["#2e7d32" if m in ALTRUISTIC else "#c62828" for m in ORDER]
y = np.arange(len(ORDER))[::-1]

a = ax[0]
small = [rows[m]["refill_small"] / max(rows[m]["events_small"], 1) for m in ORDER]
a.barh(y + 0.2, small, 0.4, color=col, alpha=0.45, label="N = 8, 18")
a.barh(y - 0.2, [0] * len(ORDER), 0.4, color=col)
for yi, m in zip(y, ORDER):
    r = rows[m]
    a.text(min(r["refill_small"] / max(r["events_small"], 1), 1) + 0.02, yi + 0.2, f"{r['refill_small']}/{r['events_small']}", va="center", fontsize=10)
    a.text(0.02, yi - 0.2, f"{r['refill_large']}/{r['events_large']}", va="center", fontsize=10)
a.set_yticks(y, [NAME[m] for m in ORDER])
a.set_xlim(0, 1.18)
a.set_xlabel("Share of emptied blocks that are refilled")
a.set_title("(a) Refilling an empty block", loc="left", fontsize=13, fontweight="bold")
a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.45), plt.Rectangle((0, 0), 1, 1, color="grey")],
         labels=["N = 8, 18", "N = 45 to 450"], fontsize=10, loc="lower right")

a = ax[1]
for m, c in zip(ORDER, col):
    r = rows[m]
    a.scatter(r["costly_fills"], r["emptied"], color=c, s=45, zorder=3)
    off = {"gpt-5.6-luna": (-2, 9, "right"), "claude-opus-4-6": (4, 6, "left"), "o3-mini": (8, -4, "left"),
           "claude-sonnet-4-6": (-6, -18, "left"), "gemini-2.5-pro": (-6, 7, "right")}.get(m, (5, 3, "left"))
    a.annotate(NAME[m], (r["costly_fills"], r["emptied"]), fontsize=10, xytext=off[:2], textcoords="offset points", ha=off[2])
a.set_xlabel("Costly replenishing moves per run")
a.set_ylabel("Share of runs with an empty block")
a.set_ylim(-0.05, 1.12)
a.set_xlim(0, 32)
a.text(0.03, 0.04, f"N = 45 to 450\nSpearman $\\rho$ = {rho.statistic:.2f}", transform=a.transAxes, ha="left", va="bottom", fontsize=11)
a.set_title("(b) Preventing empty blocks", loc="left", fontsize=13, fontweight="bold")

a = ax[2]
Ns = [8, 12, 18, 20, 45, 99, 225, 450]
alphas = sorted({r["alpha"] for r in P})
Z = np.array([[next(r["opt"] for r in P if r["beta"] == 15.0 and r["alpha"] == al and r["N"] == N) for N in Ns] for al in alphas])
im = a.imshow(Z, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
a.contour(Z, levels=[0.5], colors="black", linewidths=1.2)
a.set_xticks(range(len(Ns)), Ns)
a.set_yticks(range(0, len(alphas), 2), [f"{alphas[i]:.1f}" for i in range(0, len(alphas), 2)])
a.set_xlabel("Society size N")
a.set_ylabel(r"Altruism weight $\alpha$")
a.set_title(r"(c) Rule agents reaching the optimum", loc="left", fontsize=13, fontweight="bold")
fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
fig.tight_layout()
os.makedirs(os.path.join(RES, "figures"), exist_ok=True)
fig.savefig(os.path.join(RES, "figures", "fig_empty_block.png"), dpi=200)
fig.savefig(os.path.join(ROOT, "paper_figures", "fig_empty_block.pdf"), bbox_inches="tight")

print("spearman", rho)
print("model    LLM optimal (N>=45) vs logit with fitted alpha, beta")
for m in ORDER:
    print(f"{NAME[m]:18s}", " ".join(f"{T[m][N]['opt']:.2f}/{L[m][N]['opt']:.2f}" for N in LARGE))
