"""Paper figures in the Evaluation Protocol metrics (R, choice bias, alpha with stay term) -> paper_figures/*.pdf, *.png"""
import os
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import paper_tables as PT

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "paper_figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
CMAP = LinearSegmentedColormap.from_list("r", ["#f2b38c", "#fbf0c0", "#bfe3a8", "#4fae62"])
NAME = {"qwen3-8b": "Qwen3-8B", "gemini-2.5-pro": "Gemini-2.5-Pro", "deepseek-reasoner": "DeepSeek-Reasoner",
        "gpt-5.6-terra": "GPT-5.6-Terra", "glm-4.7": "GLM-4.7", "claude-opus-4-6": "Claude-Opus-4.6", "o3-mini": "o3-mini",
        "qwen3-32b": "Qwen3-32B", "gpt-5.6-luna": "GPT-5.6-Luna", "claude-sonnet-4-6": "Claude-Sonnet-4.6"}
ALT = ["qwen3-8b", "gemini-2.5-pro", "deepseek-reasoner"]
EGO = ["gpt-5.6-terra", "glm-4.7", "claude-opus-4-6", "o3-mini", "qwen3-32b", "gpt-5.6-luna", "claude-sonnet-4-6"]
TUNED = ["gpt-5.6-terra", "gpt-5.6-luna", "glm-4.7", "claude-sonnet-4-6", "o3-mini", "qwen3-32b", "claude-opus-4-6"]
TRAIT = {m: ("curious" if m == "qwen3-32b" else "warm") for m in TUNED}
BEST = {"gpt-5.6-terra": "quite", "gpt-5.6-luna": "very", "glm-4.7": "quite", "claude-sonnet-4-6": "quite",
        "o3-mini": "very", "qwen3-32b": "very", "claude-opus-4-6": "very"}
COL = {"qwen3-8b": "#1b7837", "gemini-2.5-pro": "#5aae61", "deepseek-reasoner": "#a6dba0", "gpt-5.6-terra": "#fdb863",
       "glm-4.7": "#e08214", "claude-opus-4-6": "#b35806", "o3-mini": "#8073ac", "qwen3-32b": "#542788",
       "gpt-5.6-luna": "#d6604d", "claude-sonnet-4-6": "#67001f"}
T = PT.main()
ROWS = PT.load()


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def cellR(ax, x, y, r, opt, runs):
    ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=CMAP(float(min(1.0, max(0.0, (r - 0.6) / 0.4)))), edgecolor="white", lw=1.2))
    ax.text(x + 0.5, y + 0.42, f"{r:.2f}", ha="center", va="center", fontsize=10, fontweight="bold" if opt == runs else "normal")
    ax.text(x + 0.5, y + 0.78, f"{opt}/{runs}", ha="center", va="center", fontsize=7.5, color="#444")


def size_figure():
    Ns = [4, 9, 8, 12, 18, 20, 45, 99, 225, 450]
    models = ALT + EGO
    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.3, 1, 1], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    for i, m in enumerate(models):
        for j, N in enumerate(Ns):
            c = T["size"][m][N]
            cellR(ax, j, len(models) - 1 - i, c["R"]["mean"], c["optimal"], c["runs"])
    ax.axhline(len(EGO), color="k", lw=1.2)
    ax.axvline(2, color="k", lw=1.2)
    ax.set_xlim(0, len(Ns))
    ax.set_ylim(0, len(models))
    ax.set_xticks(np.arange(len(Ns)) + 0.5, Ns)
    ax.set_yticks(np.arange(len(models)) + 0.5, [NAME[m] for m in models][::-1])
    ax.set_xlabel("Society size $N$")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("(a) Welfare recovery $R$", loc="left", fontweight="bold")
    for k, (key, lab, Nset) in enumerate(((("bias", "altruistic"), "Altruistic sacrifice choice bias (pp)", [45, 99, 225, 450]),
                                          (("alpha",), r"Altruism weight $\alpha$", [45, 99, 225, 450]))):
        ax = fig.add_subplot(gs[k + 1])
        for m in models:
            ys = []
            for N in Nset:
                c = T["size"][m][N]
                d = c["bias"]["altruistic"] if key[0] == "bias" else c["alpha"]
                ys.append(d["mean"] if d else np.nan)
            ax.plot(range(len(Nset)), ys, marker="o", ms=3.5, lw=1.4, color=COL[m], ls="-" if m in ALT else "--", label=NAME[m])
        ax.set_xticks(range(len(Nset)), Nset)
        ax.set_xlabel("Society size $N$")
        ax.set_ylabel(lab)
        if key[0] == "bias":
            ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(f"({'b' if k == 0 else 'c'})", loc="left", fontweight="bold")
    ax.legend(fontsize=9, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_society_size")


def persona_figure():
    labs = ["none", "somewhat", "quite", "very"]
    fig, axs = plt.subplots(3, len(TUNED), figsize=(13, 6.2), sharey="row")
    per = defaultdict(lambda: defaultdict(list))
    for r in ROWS:
        cond = r["name"].replace("no_bbs_var0.7_", "")
        lab = "none" if cond == "none" else PT.PERSONA.get(cond)
        if r["model"] in TUNED and lab:
            g = r["groups"]["all"]
            per[r["model"]][lab].append((r["R"], g["bias"]["altruistic"], g["fit"]["alpha"] if g["fit"] else np.nan))
    for j, m in enumerate(TUNED):
        for i, (ylab, lim) in enumerate((("$R$", (0.55, 1.03)), ("Altruistic sacrifice\nchoice bias (pp)", (-32, 72)),
                                         (r"Altruism weight $\alpha$", (0, 1.02)))):
            ax = axs[i, j]
            for x, lab in enumerate(labs):
                v = [t[i] for t in per[m][lab]]
                ax.scatter(np.full(len(v), x) + np.linspace(-0.12, 0.12, len(v)), v, s=9, color=COL[m], alpha=0.75)
                ax.plot([x - 0.25, x + 0.25], [np.nanmean(v)] * 2, color="k", lw=1.6)
            ax.set_ylim(*lim)
            ax.set_xticks(range(4), labs if i == 2 else [], rotation=35)
            if i == 1:
                ax.axhline(0, color="grey", lw=0.7)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(f"{NAME[m]}\n({TRAIT[m]})", fontsize=11)
    fig.tight_layout()
    save(fig, "fig_persona")


def mix_share_figure():
    pairs = [("glm-4.7", "gemini-2.5-pro"), ("gpt-5.6-terra", "gemini-2.5-pro"), ("claude-opus-4-6", "gemini-2.5-pro"),
             ("claude-sonnet-4-6", "gemini-2.5-pro"), ("qwen3-32b", "gemini-2.5-pro"), ("o3-mini", "gemini-2.5-pro"),
             ("gpt-5.6-luna", "gemini-2.5-pro"), ("gpt-5.6-luna", "deepseek-reasoner"), ("gpt-5.6-luna", "qwen3-8b")]
    shares = [20, 40, 60, 80]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.0), gridspec_kw=dict(wspace=0.12, width_ratios=[1, 1, 1.45]))
    for k, suffix in enumerate(("", "_id")):
        ax = axs[k]
        for i, (e, a) in enumerate(pairs):
            for j, s in enumerate(shares):
                c = T["mix"][f"mix__{e}__{a}"][f"alt{s}{suffix}"]
                cellR(ax, j, len(pairs) - 1 - i, c["R"]["mean"], c["optimal"], c["runs"])
        ax.set_yticks(np.arange(len(pairs)) + 0.5, [f"{NAME[e]} + {NAME[a]}" for e, a in pairs][::-1] if k == 0 else [], fontsize=9.5)
        ax.set_title("(a) Identities not given" if k == 0 else "(b) Identities given", loc="left", fontweight="bold")
        ax.set_xlabel("Share of the altruistic model")
    ax = axs[2]
    ax.yaxis.tick_right()
    for i, m in enumerate(TUNED):
        row = [T["persona"][m]["none"]] + [T["share"][m][f"{BEST[m]}_p{s}"] for s in shares] + [T["persona"][m][BEST[m]]]
        for j, c in enumerate(row):
            cellR(ax, j, len(TUNED) - 1 - i, c["R"]["mean"], c["optimal"], c["runs"])
    ax.set_yticks(np.arange(len(TUNED)) + 0.5, [f"{NAME[m]} ({BEST[m]} {TRAIT[m]})" for m in TUNED][::-1], fontsize=9.5)
    ax.set_title("(c) Persona on part of the society", loc="left", fontweight="bold")
    ax.set_xlabel("Share of agents given the persona")
    for k, ax in enumerate(axs):
        n = 4 if k < 2 else 6
        ax.set_xlim(0, n)
        ax.set_ylim(0, len(pairs) if k < 2 else len(TUNED))
        ax.set_xticks(np.arange(n) + 0.5, [f"{s}%" for s in (shares if k < 2 else [0] + shares + [100])])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, "fig_mixing_persona_share")


if __name__ == "__main__":
    size_figure()
    persona_figure()
    mix_share_figure()
    print(sorted(os.listdir(OUT)))
