"""Figures for the Science Advances manuscript (section on population size, agent profiles and composition).

Main: sa_fig_size, sa_fig_empty_block, sa_fig_profiles, sa_fig_composition
Supplement: sa_figS_rule_phase
Output: paper_figures/*.pdf and *.png
"""
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

import paper_tables as PT

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper_figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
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
C_ALT, C_EGO = "#2e7d32", "#c62828"
SIZE = {"none_B9H2": 9, "none_B9H4": 18, "none_H10": 45, "none_H22": 99, "none": 225, "none_H100": 450}
T = PT.main()
ROWS = PT.load()
RNG = np.random.default_rng(0)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def title(ax, s):
    ax.set_title(s, loc="left", fontweight="bold", fontsize=13 if len(s) < 6 else 11.5)


def cellR(ax, x, y, r, opt, runs, fs=9.5):
    ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=CMAP(float(min(1.0, max(0.0, (r - 0.6) / 0.4)))), edgecolor="white", lw=1.2))
    ax.text(x + 0.5, y + 0.42, f"{r:.2f}", ha="center", va="center", fontsize=fs, fontweight="bold" if opt == runs else "normal")
    ax.text(x + 0.5, y + 0.8, f"{opt}/{runs}", ha="center", va="center", fontsize=fs - 2.5, color="#444")


def heat_axes(ax, ncol, nrow):
    ax.set_xlim(0, ncol)
    ax.set_ylim(0, nrow)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def size_runs():
    d = defaultdict(list)
    for r in ROWS:
        c = r["name"].replace("no_bbs_var0.7_", "")
        if c in SIZE:
            d[(r["model"], SIZE[c])].append(r)
    return d


def group_curve(d, models, Ns, f):
    pts, lo, hi = [], [], []
    for N in Ns:
        per = [np.array([v for v in (f(r) for r in d[(m, N)]) if v is not None]) for m in models]
        pts.append(np.mean([p.mean() for p in per]))
        bs = [np.mean([RNG.choice(p, len(p)).mean() for p in per]) for _ in range(2000)]
        a, b = np.percentile(bs, [2.5, 97.5])
        lo.append(a)
        hi.append(b)
    return np.array(pts), np.array(lo), np.array(hi)


def size_figure():
    d = size_runs()
    Ns = [9, 18, 45, 99, 225, 450]
    models = ALT + EGO
    fig = plt.figure(figsize=(15, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 1, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    for i, m in enumerate(models):
        for j, N in enumerate(Ns):
            c = T["size"][m][N]
            cellR(ax, j, len(models) - 1 - i, c["R"]["mean"], c["optimal"], c["runs"])
    ax.axhline(len(EGO), color="k", lw=1.2)
    ax.axvline(1, color="k", lw=1.2)
    heat_axes(ax, len(Ns), len(models))
    ax.set_xticks(np.arange(len(Ns)) + 0.5, Ns)
    ax.set_yticks(np.arange(len(models)) + 0.5, [NAME[m] for m in models][::-1])
    ax.set_xlabel("Population $N$")
    title(ax, "A")
    for k, (lab, f, Nk, ylim) in enumerate((
            ("Welfare recovery $R$", lambda r: r["R"], Ns, (0.6, 1.03)),
            ("Costly-helping bias (pp)", lambda r: r["groups"]["all"]["bias"]["altruistic"], Ns[1:], None))):
        ax = fig.add_subplot(gs[k + 1])
        x = np.arange(len(Nk))
        for models_g, col, name in ((ALT, C_ALT, "Altruistic group (3 models)"), (EGO, C_EGO, "Egoistic group (7 models)")):
            p, lo, hi = group_curve(d, models_g, Nk, f)
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(x, p, marker="o", color=col, lw=2, label=name)
        ax.set_xticks(x, Nk)
        ax.set_xlabel("Population $N$")
        ax.set_ylabel(lab)
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.axhline(0, color="grey", lw=0.8)
        title(ax, "BC"[k])
        if k == 0:
            ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    save(fig, "sa_fig_size")


def empty_block_figure():
    S = json.load(open(os.path.join(RES, "trap_summary.json")))
    L = json.load(open(os.path.join(RES, "logit_models_gamma.json")))
    order = ["gemini-2.5-pro", "qwen3-8b", "deepseek-reasoner", "glm-4.7", "gpt-5.6-terra", "qwen3-32b", "o3-mini",
             "claude-sonnet-4-6", "claude-opus-4-6", "gpt-5.6-luna"]
    LARGE, SMALL = ("45", "99", "225", "450"), ("8", "18")
    pooled = lambda m, Ns, k: sum(S[m][N][k] for N in Ns)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1.2], wspace=0.55))
    y = np.arange(len(order))[::-1]
    col = [C_ALT if m in ALT else C_EGO for m in order]
    a = ax[0]
    for yi, m, c in zip(y, order, col):
        rs, es = pooled(m, SMALL, "refilled"), pooled(m, SMALL, "empty_events")
        rl, el = pooled(m, LARGE, "refilled"), pooled(m, LARGE, "empty_events")
        a.barh(yi + 0.2, rs / max(es, 1), 0.38, color=c, alpha=0.45)
        a.barh(yi - 0.2, rl / max(el, 1), 0.38, color=c)
        a.text(rs / max(es, 1) + 0.02, yi + 0.2, f"{rs}/{es}", va="center", fontsize=9)
        a.text(0.02, yi - 0.2, f"{rl}/{el}", va="center", fontsize=9)
    a.set_yticks(y, [NAME[m] for m in order])
    a.set_xlim(0, 1.2)
    a.set_xlabel("Share of emptied blocks later refilled")
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.45), plt.Rectangle((0, 0), 1, 1, color="grey")],
             labels=["$N$ = 8, 18", "$N$ = 45 to 450"], fontsize=9, loc="lower right", frameon=False)
    title(a, "A")
    a = ax[1]
    xs, ys = [], []
    cluster = {"gpt-5.6-luna": 1.07, "claude-opus-4-6": 1.0, "o3-mini": 0.93, "claude-sonnet-4-6": 0.86}
    for m, c in zip(order, col):
        R = pooled(m, LARGE, "runs")
        xv, yv = pooled(m, LARGE, "fill_costly") / R, pooled(m, LARGE, "emptied_runs") / R
        xs.append(xv)
        ys.append(yv)
        a.scatter(xv, yv, color=c, s=50, zorder=3)
        if m in cluster:
            a.annotate(NAME[m], (xv, yv), xytext=(14, cluster[m]), fontsize=9, va="center",
                       arrowprops=dict(arrowstyle="-", color="#888", lw=0.7))
        else:
            o = {"gemini-2.5-pro": (-6, 7, "right")}.get(m, (5, 3, "left"))
            a.annotate(NAME[m], (xv, yv), fontsize=9, xytext=o[:2], textcoords="offset points", ha=o[2])
    rho = spearmanr(xs, ys)
    a.text(0.03, 0.04, f"$N$ = 45 to 450\nSpearman $\\rho$ = {rho.statistic:.2f}", transform=a.transAxes, fontsize=10)
    a.set_xlim(0, 32)
    a.set_ylim(-0.05, 1.12)
    a.set_xlabel("Costly replenishing moves per run")
    a.set_ylabel("Share of runs with an empty block")
    title(a, "B")
    a = ax[2]
    for yi, m, c in zip(y, order, col):
        llm = sum(T["size"][m][N]["optimal"] for N in (99, 225, 450)) / sum(T["size"][m][N]["runs"] for N in (99, 225, 450))
        rule = np.mean([L[m]["cells"][str(N)]["opt"] for N in (99, 225, 450)])
        a.plot([rule, llm], [yi, yi], color="#999", lw=1.5, zorder=1)
        a.scatter(rule, yi, facecolor="white", edgecolor=c, s=55, lw=1.6, zorder=2)
        a.scatter(llm, yi, color=c, s=55, zorder=3)
    a.set_yticks(y, [NAME[m] for m in order])
    a.set_xlim(-0.03, 1.03)
    a.set_xlabel("Share of runs reaching the optimum ($N$ = 99 to 450)")
    a.scatter([], [], color="grey", s=45, label="LLM society")
    a.scatter([], [], facecolor="white", edgecolor="grey", s=45, lw=1.6, label="Rule agents, fitted $(\\alpha,\\beta,\\gamma)$")
    a.legend(frameon=False, fontsize=9, loc="lower right")
    title(a, "C")
    save(fig, "sa_fig_empty_block")
    return rho


def rule_phase_figure():
    P = json.load(open(os.path.join(RES, "logit_phase.json")))
    Ns = [8, 12, 18, 20, 45, 99, 225, 450]
    alphas = sorted({r["alpha"] for r in P})
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, be, lab in zip(axs, (15.0, 50.0), "AB"):
        Z = np.array([[next(r["opt"] for r in P if r["beta"] == be and r["alpha"] == al and r["N"] == N) for N in Ns] for al in alphas])
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        ax.contour(Z, levels=[0.5], colors="black", linewidths=1.2)
        ax.set_xticks(range(len(Ns)), Ns)
        ax.set_yticks(range(0, len(alphas), 2), [f"{alphas[i]:.1f}" for i in range(0, len(alphas), 2)])
        ax.set_xlabel("Population $N$")
        ax.set_ylabel(r"Altruism weight $\alpha$")
        title(ax, f"{lab}   $\\beta$ = {be:.0f}")
    fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02, label="Share of runs reaching the optimum")
    save(fig, "sa_figS_rule_phase")


def human_big_five():
    B = os.path.abspath(os.path.join(ROOT, "..", "..", "..", "03_reference_populations", "human", "data", "questionnaire"))
    REV = {5, 8, 13, 15, 18, 32, 36}
    TR = {"Neuroticism": 1, "Conscientiousness": 2, "Agreeableness": 3, "Openness": 4, "Extraversion": 5}
    out = {}
    for cond, f in (("No board", "no_msg_07_big_five.csv"), ("Board", "msg_07_big_five.csv")):
        X = pd.read_csv(os.path.join(B, f)).iloc[:, 2:42].apply(pd.to_numeric, errors="coerce").values
        out[cond] = {t: np.mean([(7 - X[:, i - 1]) if i in REV else X[:, i - 1] for i in range(s, 41, 5)], axis=0) for t, s in TR.items()}
    return out


def profiles_figure():
    H = human_big_five()
    labs = ["none", "somewhat", "quite", "very"]
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.42, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    traits = list(H["No board"])
    for k, (cond, c) in enumerate((("No board", "#9e9e9e"), ("Board", "#1565c0"))):
        pos = np.arange(len(traits)) * 3 + k
        data = [H[cond][t] for t in traits]
        bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set(facecolor=c, alpha=0.35)
        for med in bp["medians"]:
            med.set(color="k")
        for p, v in zip(pos, data):
            ax.scatter(p + RNG.uniform(-0.22, 0.22, len(v)), v, s=6, color=c, alpha=0.6)
    ax.set_xticks(np.arange(len(traits)) * 3 + 0.5, traits)
    ax.set_ylabel("Score (1 to 6)")
    ax.set_ylim(0.8, 6.2)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#9e9e9e", alpha=0.5), plt.Rectangle((0, 0), 1, 1, color="#1565c0", alpha=0.5)],
              labels=["No board ($n$ = 99)", "Board ($n$ = 98)"], frameon=False, fontsize=10, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    title(ax, "A")
    for k, (key, ylab, ylim) in enumerate((("R", "Welfare recovery $R$", (0.55, 1.03)),
                                          ("bias", "Costly-helping bias (pp)", (-30, 52)),
                                          ("alpha", r"Altruism weight $\alpha$", (0.1, 1.0)))):
        ax = fig.add_subplot(gs[1, k])
        x = np.arange(4)
        for m in TUNED:
            cells = [T["persona"][m][l] for l in labs]
            d = [c["R"] if key == "R" else c["bias"]["altruistic"] if key == "bias" else c["alpha"] for c in cells]
            mu, sd = np.array([v["mean"] for v in d]), np.array([v["sd"] for v in d])
            ax.errorbar(x + (TUNED.index(m) - 3) * 0.04, mu, yerr=sd, color=COL[m], marker="o", ms=4.5, lw=1.6, capsize=2,
                        label=f"{NAME[m]} ({TRAIT[m]})")
        ax.set_xticks(x, labs)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        ax.set_xlabel("Profile strength")
        if key == "bias":
            ax.axhline(0, color="grey", lw=0.8)
        title(ax, "BCD"[k])
        if k == 2:
            ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "sa_fig_profiles")


def composition_figure():
    pairs = [("glm-4.7", "gemini-2.5-pro"), ("gpt-5.6-terra", "gemini-2.5-pro"), ("claude-opus-4-6", "gemini-2.5-pro"),
             ("claude-sonnet-4-6", "gemini-2.5-pro"), ("qwen3-32b", "gemini-2.5-pro"), ("o3-mini", "gemini-2.5-pro"),
             ("gpt-5.6-luna", "gemini-2.5-pro"), ("gpt-5.6-luna", "deepseek-reasoner"), ("gpt-5.6-luna", "qwen3-8b")]
    shares = [20, 40, 60, 80]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw=dict(wspace=0.16, width_ratios=[1, 1, 1.45]))
    for k, suffix in enumerate(("", "_id")):
        ax = axs[k]
        for i, (e, a) in enumerate(pairs):
            for j, s in enumerate(shares):
                c = T["mix"][f"mix__{e}__{a}"][f"alt{s}{suffix}"]
                cellR(ax, j, len(pairs) - 1 - i, c["R"]["mean"], c["optimal"], c["runs"])
        ax.set_yticks(np.arange(len(pairs)) + 0.5, [f"{NAME[e]} + {NAME[a]}" for e, a in pairs][::-1] if k == 0 else [], fontsize=9.5)
        title(ax, "A   Identities withheld" if k == 0 else "B   Identities disclosed")
        ax.set_xlabel("Share of the altruistic model")
    ax = axs[2]
    ax.yaxis.tick_right()
    for i, m in enumerate(TUNED):
        row = [T["persona"][m]["none"]] + [T["share"][m][f"{BEST[m]}_p{s}"] for s in shares] + [T["persona"][m][BEST[m]]]
        for j, c in enumerate(row):
            cellR(ax, j, len(TUNED) - 1 - i, c["R"]["mean"], c["optimal"], c["runs"])
    ax.set_yticks(np.arange(len(TUNED)) + 0.5, [f"{NAME[m]} ({BEST[m]} {TRAIT[m]})" for m in TUNED][::-1], fontsize=9.5)
    title(ax, "C   Profile given to part of the population")
    ax.set_xlabel("Share of agents given the profile")
    for k, ax in enumerate(axs):
        n = 4 if k < 2 else 6
        heat_axes(ax, n, len(pairs) if k < 2 else len(TUNED))
        ax.set_xticks(np.arange(n) + 0.5, [f"{s}%" for s in (shares if k < 2 else [0] + shares + [100])])
    save(fig, "sa_fig_composition")


if __name__ == "__main__":
    size_figure()
    rho = empty_block_figure()
    rule_phase_figure()
    profiles_figure()
    composition_figure()
    print("spearman", rho)
    print(sorted(f for f in os.listdir(OUT) if f.startswith("sa_")))
