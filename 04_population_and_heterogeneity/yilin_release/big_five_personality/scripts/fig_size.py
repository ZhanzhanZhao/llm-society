"""Fig. 3 (main text): sacrifice bias and recovery by population size, five selected runs per model and size.

A, B: run-level altruistic-sacrifice bias and recovery R per model; C, D: three-model minus seven-model gap
within each seed. Data: results/size_runs_fig3.json (scripts/size_runs.py).
Output: paper_figures/2026-11-24/city_size_boxplots.{pdf,png}; with --full the 450-resident column is added
(city_size_boxplots_full).
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "figstyle"))
import sa_style as S  # noqa: E402

OUT = os.path.join(ROOT, "paper_figures", "2026-11-24")
FULL = "--full" in sys.argv
SIZES = [9, 18, 45, 99, 225] + ([450] if FULL else [])
JIT = np.array([-0.16, -0.08, 0.0, 0.08, 0.16])


def box(ax, x, vals, color, light, width=0.5, lw=0.7):
    v = np.asarray([u for u in vals if u is not None], float)
    if v.size == 0:
        return
    bp = ax.boxplot([v], positions=[x], widths=width, whis=1.5, showfliers=False, patch_artist=True,
                    medianprops=dict(color=color, linewidth=lw + 0.3), boxprops=dict(facecolor=light, edgecolor=color,
                                                                                     linewidth=lw),
                    whiskerprops=dict(color=color, linewidth=lw), capprops=dict(color=color, linewidth=lw))
    del bp
    ax.scatter(x + JIT[:v.size], v, s=5.5, color=color, edgecolor="white", linewidth=0.3, zorder=3)
    ax.scatter([x], [v.mean()], marker="D", s=9, color=S.INK, edgecolor="white", linewidth=0.4, zorder=4)


def shade_undefined(ax):
    ax.axvspan(-0.42, 0.42, color="#f3f4f6", zorder=0, linewidth=0)


def main():
    S.use()
    D = json.load(open(os.path.join(ROOT, "results", "size_runs_fig3.json")))
    nx = len(SIZES)
    rowh, axh = 0.385, 0.30
    top, bottom = 0.30, 0.36
    names, wA, gAB, wB, gBC = 1.16, 1.68 + 0.10 * FULL, 0.30, 1.44 + 0.10 * FULL, 0.62 - 0.06 * FULL
    wC = S.WIDTH - names - wA - gAB - wB - gBC
    H = top + 10 * rowh + bottom
    fig = plt.figure(figsize=(S.WIDTH, H))

    def ax_at(x, y_top, w, h):
        return fig.add_axes([x / S.WIDTH, 1 - (y_top + h) / H, w / S.WIDTH, h / H])

    xs = np.arange(nx)
    for i, m in enumerate(S.ORDER):
        alt = m in S.ALT_MODELS
        col, light = (S.ALT, S.ALT_LIGHT) if alt else (S.SELF, S.SELF_LIGHT)
        yt = top + i * rowh + (0.06 if i >= 3 else 0.0)
        axA = ax_at(names, yt, wA, axh)
        axB = ax_at(names + wA + gAB, yt, wB, axh)
        for j, n in enumerate(SIZES):
            runs = D[f"{n}|{m}"]
            if n != 9:
                box(axA, j, [r["bias"] for r in runs], col, light)
            box(axB, j, [r["R"] for r in runs], col, light)
        shade_undefined(axA)
        axA.axhline(0, color=S.AXIS, linewidth=0.5, linestyle=(0, (2.5, 2)), zorder=1)
        axB.axhline(1, color=S.AXIS, linewidth=0.5, linestyle=(0, (2.5, 2)), zorder=1)
        axA.set_ylim(-42, 75)
        axA.set_yticks([-30, 0, 30, 60])
        axA.set_yticklabels(["", "0", "", "60"])
        axB.set_ylim(0.56, 1.06)
        axB.set_yticks([0.6, 0.8, 1.0])
        axB.set_yticklabels(["0.6", "", "1"])
        for ax in (axA, axB):
            ax.set_xlim(-0.5, nx - 0.5)
            ax.set_xticks(xs)
            ax.tick_params(axis="both", labelsize=6.3)
            ax.tick_params(axis="x", length=0 if i < 9 else 2.5, labelbottom=(i == 9))
            ax.spines["bottom"].set_color("#b9bec4")
        if i == 9:
            for ax in (axA, axB):
                ax.set_xticklabels([str(n) for n in SIZES], fontsize=S.SIZE - 0.5)
                ax.set_xlabel("Population (residents)")
        fig.text((names - 0.17) / S.WIDTH, 1 - (yt + axh / 2) / H, S.NAME[m], ha="right", va="center",
                 fontsize=S.SIZE, color=S.INK)
    # group divider
    ydiv = top + 3 * rowh - 0.015
    fig.add_artist(plt.Line2D([0.08 / S.WIDTH, (names + wA + gAB + wB) / S.WIDTH], [1 - ydiv / H] * 2,
                              color="#9aa0a6", linewidth=0.6, transform=fig.transFigure))
    # C, D: gaps within seed
    xC = names + wA + gAB + wB + gBC
    gCD = 0.36
    hC = (10 * rowh + 0.06 - axh + axh - gCD) / 2 - 0.02
    axC = ax_at(xC, top, wC, hC)
    axD = ax_at(xC, top + hC + gCD, wC, 10 * rowh + 0.06 - rowh + axh - hC - gCD)
    for ax, key in ((axC, "bias"), (axD, "R")):
        means = []
        for j, n in enumerate(SIZES):
            gaps = []
            for k in range(5):
                def gm(models):
                    v = [D[f"{n}|{mm}"][k][key] for mm in models]
                    v = [u for u in v if u is not None]
                    return np.mean(v) if v else None
                a, s = gm(S.ALT_MODELS), gm(S.SELF_MODELS)
                gaps.append(None if a is None or s is None else a - s)
            if n == 9 and key == "bias":
                means.append(np.nan)
                continue
            box(ax, j, gaps, S.GAP, "#d9deea", width=0.52)
            means.append(np.mean([g for g in gaps if g is not None]))
        ax.plot(xs, means, color=S.GAP, linewidth=0.8, zorder=2, alpha=0.8)
        ax.axhline(0, color=S.AXIS, linewidth=0.5, linestyle=(0, (2.5, 2)), zorder=1)
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(n) for n in SIZES], fontsize=S.SIZE - 0.5)
        ax.tick_params(axis="y", labelsize=S.SIZE - 0.5)
    axD.set_xlabel("Population (residents)")
    shade_undefined(axC)
    axC.set_ylim(-4, 45)
    axC.set_yticks([0, 10, 20, 30, 40])
    axC.set_ylabel("Difference (pp)")
    axD.set_ylim(-0.04, 0.29)
    axD.set_yticks([0, 0.1, 0.2])
    axD.set_ylabel("Difference in $R$")

    # panel letters and titles
    for x, y, letter, title in [(0.0, 0.0, "A", "Altruistic-sacrifice bias (pp)"),
                                (names + wA + gAB - 0.2, 0.0, "B", "Recovery ratio $R$"),
                                (xC - 0.5, 0.0, "C", "Gap in sacrifice bias"),
                                (xC - 0.5, top + hC + gCD - 0.27, "D", "Gap in recovery")]:
        S.panel_letter(fig, x, y + 0.03, letter)
        tx = x + 0.2
        fig.text(tx / S.WIDTH, 1 - (y + 0.115) / H, title, ha="left", va="center", fontweight="bold")

    os.makedirs(OUT, exist_ok=True)
    print(S.save(fig, os.path.join(OUT, "city_size_boxplots_full.pdf" if FULL else "city_size_boxplots.pdf")))


if __name__ == "__main__":
    main()
