"""Supplementary population-size figures in the paper's figure style (2026-11-24). Same content and layout as the
earlier versions, so their captions stay valid; only the look follows the main figures.

  city_size_cooperation_v2       fig:size_mechanisms   (results/size_full_cohort.json, utility rule)
  city_size_grouping_robustness_v2  fig:size_grouping_robustness (results/size_runs_fig3.json)
  sa_fig_empty_block_v2          fig:empty_block       (results/trap_summary.json, logit_models_gamma.json, paper_tables.json)
  sa_figS_rule_phase_v2          fig:rule_phase        (results/logit_phase.json)
Output: paper_figures/2026-11-24/
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "figstyle"))
import sa_style as S  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper_figures", "2026-11-24")
W = S.WIDTH
MINUS = "−"
SHARE_CMAP = LinearSegmentedColormap.from_list("share", ["#d9622b", "#f2c19b", "#f7f2e6", "#a6d8b8", "#16805f"])


def signed(t):
    return (f"{t:+g}" if t else "0").replace("-", MINUS)


def plain(t):
    return f"{t:g}".replace("-", MINUS)


def letter(fig, ax, s, title, dx=-0.35, dy=0.06):
    """Panel letter and bold title just above an axes, positioned in inches."""
    H = fig.get_size_inches()[1]
    bb = ax.get_position()
    x, y = bb.x0 * W + dx, (1 - bb.y1) * H - dy
    S.panel_letter(fig, x, y - 0.13, s)
    if title:
        fig.text((x + 0.2) / W, 1 - (y - 0.045) / H, title, ha="left", va="center", fontweight="bold")


# ---------------------------------------------------------------- fig:size_mechanisms
def u(rho):
    return 2 * rho if rho <= 0.5 else 1.5 - rho


def first_return(N):
    cap = N // 9 * 2 if N >= 18 else 4
    cap = {18: 4, 45: 10, 99: 22, 225: 50, 450: 100}[N]
    base, rem = divmod(N, 8)
    pops = [base + (1 if i < rem else 0) for i in range(8)] + [0]
    W0 = sum(p * u(p / cap) for p in pops)
    pops[0] -= 1
    pops[8] += 1
    return sum(p * u(p / cap) for p in pops) - W0


def size_mechanisms():
    D = json.load(open(os.path.join(RES, "size_full_cohort.json")))
    M, V = D["models"], D["vacancies"]
    sizes = [18, 45, 99, 225, 450]
    fig = plt.figure(figsize=(W, 3.75))
    gs = fig.add_gridspec(2, 2, left=0.105, right=0.86, top=0.85, bottom=0.11, hspace=0.62, wspace=0.16)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1))
    y = np.arange(len(sizes))[::-1]
    for ax, key, lim, ticks in ((axA, "R", (0.57, 1.04), [0.6, 0.7, 0.8, 0.9, 1.0]),
                                (axB, "bias", (-52, 58), [-50, -25, 0, 25, 50])):
        for yi, n in zip(y, sizes):
            for grp, col, dy, mk in ((S.ALT_MODELS, S.ALT, 0.15, "s"), (S.SELF_MODELS, S.SELF, -0.15, "o")):
                v = np.array([M[f"{n}|{m}"][key] for m in grp if M[f"{n}|{m}"][key] is not None])
                ax.scatter(v, np.full(v.size, yi + dy), s=6, color=col, alpha=0.35, linewidth=0, zorder=2)
                ax.errorbar(v.mean(), yi + dy, xerr=v.std(ddof=1), fmt="none", ecolor=col, elinewidth=0.8, capsize=1.6,
                            capthick=0.8, zorder=3)
                ax.scatter(v.mean(), yi + dy, s=20, marker=mk, color=col if mk == "s" else "white",
                           edgecolor=col, linewidth=1.0, zorder=4)
        ax.axvline(1.0 if key == "R" else 0, color=S.AXIS, linewidth=0.5, linestyle=(0, (2.5, 2)), zorder=1)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([plain(t) if key == "R" else signed(t) for t in ticks])
        ax.grid(axis="x", color=S.GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    axA.set_xlabel("Recovery ratio $R$")
    axB.set_xlabel("Choice bias (pp)")
    dU = [first_return(n) for n in sizes]
    for yi, v in zip(y, dU):
        axC.plot([0, v], [yi, yi], color="#b9bec4", linewidth=1.0, zorder=1)
        axC.scatter(v, yi, s=22, marker="D", color=S.GAP, edgecolor="white", linewidth=0.4, zorder=3)
        axC.text(v + (0.025 if v > 0 else -0.025), yi, f"{v:+.2f}".replace("-", MINUS), ha="left" if v > 0 else "right",
                 va="center", fontsize=6.6)
    axC.axvline(0, color=S.AXIS, linewidth=0.5, linestyle=(0, (2.5, 2)))
    axC.set_xlim(-0.5, 0.42)
    axC.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
    axC.set_xticklabels([signed(t) for t in [-0.4, -0.2, 0, 0.2, 0.4]])
    axC.set_xlabel("Change in total utility")
    for yi, n in zip(y, sizes):
        r, t = V[str(n)]["refilled"], V[str(n)]["vacancies"]
        axD.plot([0, 100 * r / t], [yi, yi], color="#b9bec4", linewidth=1.0, zorder=1)
        axD.scatter(100 * r / t, yi, s=22, marker="D", color=S.GAP, edgecolor="white", linewidth=0.4, zorder=3,
                    clip_on=False)
        axD.text(104, yi, f"{r}/{t}", ha="left", va="center", fontsize=6.6, clip_on=False)
    axD.set_xlim(-2, 100)
    axD.set_xticks([0, 25, 50, 75, 100])
    axD.set_xlabel("Refilled (%)")
    axD.text(104, 4.75, "Refilled / total", ha="left", va="center", fontsize=6.3, color=S.AXIS, clip_on=False)
    for ax in (axA, axB, axC, axD):
        ax.set_yticks(y)
        ax.set_ylim(-0.6, len(sizes) - 0.4)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    for ax in (axB, axD):
        ax.set_yticklabels([])
    for ax in (axA, axC):
        ax.set_yticklabels([str(n) for n in sizes])
        ax.set_ylabel("Residents")
    for ax, s, t in ((axA, "A", "Collective efficiency"), (axB, "B", "Altruistic sacrifice"),
                     (axC, "C", "First move into an empty block"), (axD, "D", "Vacancies refilled")):
        letter(fig, ax, s, t, dx=-0.62 if s in "AC" else -0.2)
    handles = [Line2D([], [], marker="s", linestyle="none", color=S.ALT, markersize=4.3,
                      label="Positive baseline sacrifice bias (3 models)"),
               Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=S.SELF,
                      markeredgewidth=1.0, markersize=4.3, label="Negative (7 models)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.49, 1.0), columnspacing=1.6)
    return S.save(fig, os.path.join(OUT, "city_size_cooperation_v2.pdf"))


# ---------------------------------------------------------------- fig:size_grouping_robustness
def grouping_robustness():
    D = json.load(open(os.path.join(RES, "size_runs_fig3.json")))
    sizes = [9, 18, 45, 99, 225, 450]
    xs = np.arange(len(sizes))
    groups = [(S.ALT_MODELS + ["glm-4.7"], "Four-model group vs remaining six"),
              (S.ALT_MODELS + ["glm-4.7", "gpt-5.6-terra"], "Five-model group vs remaining five")]
    fig = plt.figure(figsize=(W, 3.7))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.985, top=0.9, bottom=0.11, hspace=0.62, wspace=0.24)
    for i, (grp, rowtitle) in enumerate(groups):
        rest = [m for m in S.ORDER if m not in grp]
        for j, key in enumerate(("bias", "R")):
            ax = fig.add_subplot(gs[i, j])
            means = []
            for k, n in enumerate(sizes):
                pts = []
                for s in range(5):
                    def gm(models):
                        v = [D[f"{n}|{m}"][s][key] for m in models]
                        v = [x for x in v if x is not None]
                        return np.mean(v) if v else None
                    a, b = gm(grp), gm(rest)
                    if a is not None and b is not None:
                        pts.append(a - b)
                if not pts:
                    means.append(np.nan)
                    continue
                ax.scatter(k + np.linspace(-0.13, 0.13, len(pts)), pts, s=7, color="#9aa6c2", edgecolor="white",
                           linewidth=0.3, zorder=3)
                means.append(np.mean(pts))
            ax.plot(xs, means, color=S.GAP, linewidth=1.1, zorder=4)
            ax.scatter(xs, means, marker="D", s=13, color=S.GAP, edgecolor="white", linewidth=0.5, zorder=5)
            ax.axhline(0, color=S.AXIS, linewidth=0.5, linestyle=(0, (2.5, 2)), zorder=1)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(n) for n in sizes])
            ax.set_xlim(-0.5, len(sizes) - 0.5)
            ax.grid(axis="y", color=S.GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.set_xlabel("Population (residents)")
            if key == "bias":
                ax.axvspan(-0.42, 0.42, color="#f0f1f3", zorder=0, linewidth=0)
                ax.set_ylim(-6, 48)
                ax.set_ylabel("Bias difference (pp)")
            else:
                ax.set_ylim(-0.04, 0.3)
                ax.set_ylabel("$R$ difference")
            lab = "ABCD"[2 * i + j]
            letter(fig, ax, lab, rowtitle + (", sacrifice bias" if key == "bias" else ", recovery"), dx=-0.5)
    return S.save(fig, os.path.join(OUT, "city_size_grouping_robustness_v2.pdf"))


# ---------------------------------------------------------------- fig:empty_block
def empty_block():
    T = json.load(open(os.path.join(RES, "trap_summary.json")))
    L = json.load(open(os.path.join(RES, "logit_models_gamma.json")))
    P = json.load(open(os.path.join(RES, "paper_tables.json")))
    LARGE, SMALL = ("45", "99", "225", "450"), ("8", "18")
    pooled = lambda m, Ns, k: sum(T[m][N][k] for N in Ns)  # noqa: E731
    order = S.ORDER
    y = np.arange(len(order))[::-1] + np.array([0.35 if m in S.ALT_MODELS else 0 for m in order])
    fig = plt.figure(figsize=(W, 2.75))
    axA = fig.add_axes([1.17 / W, 0.42 / 2.75, 1.12 / W, 2.05 / 2.75])
    axB = fig.add_axes([2.78 / W, 0.42 / 2.75, 1.25 / W, 2.05 / 2.75])
    axC = fig.add_axes([5.27 / W, 0.42 / 2.75, 1.19 / W, 2.05 / 2.75])
    for yi, m in zip(y, order):
        col, light = (S.ALT, S.ALT_LIGHT) if m in S.ALT_MODELS else (S.SELF, S.SELF_LIGHT)
        rs, es = pooled(m, SMALL, "refilled"), pooled(m, SMALL, "empty_events")
        rl, el = pooled(m, LARGE, "refilled"), pooled(m, LARGE, "empty_events")
        axA.barh(yi + 0.19, rs / max(es, 1), 0.36, color=light)
        axA.barh(yi - 0.19, rl / max(el, 1), 0.36, color=col)
        axA.text(rs / max(es, 1) + 0.03, yi + 0.19, f"{rs}/{es}", va="center", fontsize=5.6)
        axA.text(rl / max(el, 1) + 0.03, yi - 0.19, f"{rl}/{el}", va="center", fontsize=5.6)
    axA.set_xlim(0, 1.25)
    axA.set_xticks([0, 0.5, 1])
    axA.set_xticklabels(["0", "0.5", "1"])
    axA.set_xlabel("Share later refilled")
    xs, ys = [], []
    # label offsets in points; the four self-oriented models near the top left are labelled to the right in a column
    lab_off = {"gpt-5.6-luna": (16, 9), "claude-opus-4-6": (16, 1), "o3-mini": (16, -7),
               "claude-sonnet-4-6": (16, -15), "qwen3-32b": (4, -1), "gpt-5.6-terra": (-4, 0),
               "deepseek-reasoner": (-4, 1), "glm-4.7": (-4, -1), "qwen3-8b": (-4, 0), "gemini-2.5-pro": (0, 8)}
    for m in order:
        R = pooled(m, LARGE, "runs")
        xv, yv = pooled(m, LARGE, "fill_costly") / R, pooled(m, LARGE, "emptied_runs") / R
        xs.append(xv)
        ys.append(yv)
        col = S.ALT if m in S.ALT_MODELS else S.SELF
        axB.scatter(xv, yv, s=16, color=col, edgecolor="white", linewidth=0.4, zorder=3)
        dx, dy = lab_off[m]
        lead = dict(arrowstyle="-", color="#b9bec4", lw=0.5, shrinkA=0, shrinkB=2) if dx > 10 else None
        axB.annotate(S.NAME[m], (xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=5.6,
                     ha="center" if dx == 0 else ("left" if dx > 0 else "right"), va="center", color=S.INK,
                     arrowprops=lead)
    rho = spearmanr(xs, ys).statistic
    axB.text(0.04, 0.05, f"Spearman $\\rho$ = {rho:.2f}".replace("-", MINUS), transform=axB.transAxes,
             fontsize=6.6, ha="left")
    axB.set_xlim(0, 32)
    axB.set_ylim(-0.06, 1.1)
    axB.set_xlabel("Costly moves into sparse blocks")
    axB.set_ylabel("Runs with an empty block")
    axB.grid(color=S.GRID, linewidth=0.5)
    axB.set_axisbelow(True)
    for yi, m in zip(y, order):
        col = S.ALT if m in S.ALT_MODELS else S.SELF
        llm = sum(P["size"][m][str(N)]["optimal"] for N in (99, 225, 450)) / \
            sum(P["size"][m][str(N)]["runs"] for N in (99, 225, 450))
        rule = np.mean([L[m]["cells"][str(N)]["opt"] for N in (99, 225, 450)])
        axC.plot([rule, llm], [yi, yi], color="#b9bec4", linewidth=1.0, zorder=1)
        axC.scatter(rule, yi, s=18, facecolor="white", edgecolor=col, linewidth=1.0, zorder=2)
        axC.scatter(llm, yi, s=18, color=col, edgecolor="white", linewidth=0.4, zorder=3)
    axC.set_xlim(-0.04, 1.04)
    axC.set_xticks([0, 0.5, 1])
    axC.set_xticklabels(["0", "0.5", "1"])
    axC.set_xlabel("Share at the optimum")
    for ax in (axA, axC):
        ax.set_yticks(y)
        ax.set_yticklabels([S.NAME[m] for m in order])
        ax.set_ylim(-0.6, len(order) - 0.05)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=S.GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    handlesA = [plt.Rectangle((0, 0), 1, 1, color="#c9ccd0"), plt.Rectangle((0, 0), 1, 1, color="#6b6f75")]
    axA.legend(handlesA, ["$N$ = 8, 18", "$N$ = 45 to 450"], loc="lower right", fontsize=5.8, handlelength=1.0,
               borderaxespad=0.2)
    handlesC = [Line2D([], [], marker="o", linestyle="none", color="#6b6f75", markersize=3.8, label="LLM society"),
                Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#6b6f75",
                       markersize=3.8, label="Rule agents")]
    axC.legend(handles=handlesC, loc="lower right", fontsize=5.8, handletextpad=0.2, borderaxespad=0.2)
    for ax, s, t, dx in ((axA, "A", "Refilled vacancies", -1.15), (axB, "B", "Preventing vacancies", -0.45),
                         (axC, "C", "LLM and rule agents", -1.2)):
        letter(fig, ax, s, t, dx=dx, dy=0.02)
    path = S.save(fig, os.path.join(OUT, "sa_fig_empty_block_v2.pdf"))
    return path, rho


# ---------------------------------------------------------------- fig:rule_phase
def rule_phase():
    P = json.load(open(os.path.join(RES, "logit_phase.json")))
    Ns = [8, 12, 18, 20, 45, 99, 225, 450]
    alphas = sorted({r["alpha"] for r in P})
    fig = plt.figure(figsize=(W, 2.55))
    axes = [fig.add_axes([0.62 / W, 0.42 / 2.55, 2.45 / W, 1.9 / 2.55]),
            fig.add_axes([3.48 / W, 0.42 / 2.55, 2.45 / W, 1.9 / 2.55])]
    for ax, be, lab in zip(axes, (15.0, 50.0), "AB"):
        Z = np.array([[next(r["opt"] for r in P if r["beta"] == be and r["alpha"] == al and r["N"] == N)
                       for N in Ns] for al in alphas])
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap=SHARE_CMAP, vmin=0, vmax=1, interpolation="nearest")
        ax.contour(Z, levels=[0.5], colors=S.INK, linewidths=1.0)
        ax.set_xticks(range(len(Ns)))
        ax.set_xticklabels([str(n) for n in Ns])
        ax.set_yticks(range(0, len(alphas), 2))
        ax.set_yticklabels([f"{alphas[i]:.1f}" for i in range(0, len(alphas), 2)])
        ax.set_xlabel("Population $N$")
        ax.tick_params(length=2)
        for s in ax.spines.values():
            s.set_visible(False)
        if lab == "A":
            ax.set_ylabel(r"Weight $\alpha$")
        letter(fig, ax, lab, f"$\\mathbf{{\\beta = {be:.0f}}}$", dx=-0.5 if lab == "A" else -0.25)
    cax = fig.add_axes([6.08 / W, 0.42 / 2.55, 0.075 / W, 1.9 / 2.55])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, width=0.5, labelsize=6.3)
    cb.set_label("Share reaching optimum", labelpad=3, fontsize=6.8)
    return S.save(fig, os.path.join(OUT, "sa_figS_rule_phase_v2.pdf"))


def main():
    S.use()
    os.makedirs(OUT, exist_ok=True)
    print(size_mechanisms())
    print(grouping_robustness())
    print(empty_block())
    print(rule_phase())


if __name__ == "__main__":
    main()
