"""Fig. 2 (main text), heatmap version: sacrifice bias and recovery by model and population size, plus group gaps.

A: mean altruistic-sacrifice bias of the five selected runs per model and size (diverging, centred on zero).
B: mean recovery R of the same runs, with runs reaching the optimum (same colour scale as the composition figure).
C, D: three-model minus seven-model difference within each seed (points) and its mean (line).
Data: results/size_runs_fig3.json (scripts/size_runs.py). --full adds N = 450.
Output: paper_figures/2026-11-24/city_size_boxplots[_full].{pdf,png} (file names kept so the manuscript needs no edit).
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "figstyle"))
import sa_style as S  # noqa: E402

OUT = os.path.join(ROOT, "paper_figures", "2026-11-24")
FULL = "--full" in sys.argv
SIZES = [9, 18, 45, 99, 225] + ([450] if FULL else [])
BIAS_CMAP = LinearSegmentedColormap.from_list("bias", ["#d9622b", "#f2c19b", "#f7f2e6", "#a6d8b8", "#16805f"])
BIAS_NORM = Normalize(-40, 40)
R_NORM = Normalize(0.6, 1.0)


def lum(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def grid(ax, nrow, ncol, ygap_after=3):
    ax.set_xlim(-0.5, ncol - 0.5)
    ax.set_ylim(nrow + 0.25 - 0.5, -0.5)
    ax.set_xticks(range(ncol))
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=2.5)
    for s in ax.spines.values():
        s.set_visible(False)


def ypos(i):
    return i + (0.25 if i >= 3 else 0.0)


def main():
    S.use()
    D = json.load(open(os.path.join(ROOT, "results", "size_runs_fig3.json")))
    nx, n = len(SIZES), len(S.ORDER)
    cw, ch = (0.28 if FULL else 0.33), 0.245
    names, gap, top = 1.12, 0.14, 0.27
    hmap = (n + 0.25) * ch
    bottom = 0.60
    H = top + hmap + bottom
    W = S.WIDTH
    fig = plt.figure(figsize=(W, H))
    xA = names
    xB = xA + nx * cw + gap
    axA = fig.add_axes([xA / W, bottom / H, nx * cw / W, hmap / H])
    axB = fig.add_axes([xB / W, bottom / H, nx * cw / W, hmap / H])
    for ax in (axA, axB):
        grid(ax, n, nx)
    for i, m in enumerate(S.ORDER):
        y = ypos(i)
        for j, N in enumerate(SIZES):
            runs = D[f"{N}|{m}"]
            b = [r["bias"] for r in runs if r["bias"] is not None]
            if b:
                v = float(np.mean(b))
                rgb = BIAS_CMAP(BIAS_NORM(v))
                axA.add_patch(Rectangle((j - 0.5, y - 0.5), 1, 1, facecolor=rgb, edgecolor="white", linewidth=1.1))
                axA.text(j, y, f"{v:+.0f}".replace("-", "−"), ha="center", va="center", fontsize=6.8,
                         color="white" if lum(rgb) < 0.5 else S.INK)
            else:
                axA.add_patch(Rectangle((j - 0.5, y - 0.5), 1, 1, facecolor="#eceef0", edgecolor="white",
                                        linewidth=1.1))
                axA.text(j, y, "–", ha="center", va="center", fontsize=6.6, color="#8a9096")
            R = [r["R"] for r in runs]
            v = float(np.mean(R))
            k = sum(1 for x in R if x > 0.9999)
            rgb = S.R_CMAP(R_NORM(v))
            axB.add_patch(Rectangle((j - 0.5, y - 0.5), 1, 1, facecolor=rgb, edgecolor="white", linewidth=1.1))
            tc = "white" if lum(rgb) < 0.55 else S.INK
            axB.text(j, y - 0.2, f"{k}/5", ha="center", va="center", fontsize=5.0, color=tc, alpha=0.9)
            axB.text(j, y + 0.13, f"{v:.2f}", ha="center", va="center", fontsize=6.8, color=tc,
                     fontweight="bold" if k == 5 else "normal")
        col = S.ALT if m in S.ALT_MODELS else S.SELF
        fig.text((names - 0.09) / W, (bottom + hmap - (y + 0.5) * ch) / H, S.NAME[m], ha="right", va="center")
        fig.patches.append(Rectangle(((names - 0.055) / W, (bottom + hmap - (y + 0.95) * ch) / H), 0.024 / W,
                                     0.9 * ch / H, transform=fig.transFigure, color=col, linewidth=0))
    for ax in (axA, axB):
        ax.set_xlabel("Population (residents)", labelpad=2)

    # colour bars under A and B
    for x0, cmap, norm, ticks, lab in ((xA, BIAS_CMAP, BIAS_NORM, [-40, -20, 0, 20, 40], "Sacrifice bias (pp)"),
                                       (xB, S.R_CMAP, R_NORM, [0.6, 0.7, 0.8, 0.9, 1.0], "Recovery ratio $R$")):
        cax = fig.add_axes([(x0 + 0.1) / W, 0.155 / H, (nx * cw - 0.2) / W, 0.065 / H])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=1.8, width=0.5, pad=1.2, labelsize=6.2)
        cb.ax.set_xticklabels([f"{t:g}".replace("-", "−") for t in ticks])

    # C, D: group gaps within seed
    xC = xB + nx * cw + 0.62
    wC = W - xC - 0.04
    hC = (hmap - 0.62) / 2
    axC = fig.add_axes([xC / W, (bottom + hC + 0.62) / H, wC / W, hC / H])
    axD = fig.add_axes([xC / W, bottom / H, wC / W, hC / H])
    xs = np.arange(nx)
    for ax, key in ((axC, "bias"), (axD, "R")):
        means = []
        for j, N in enumerate(SIZES):
            pts = []
            for k in range(5):
                def gm(models):
                    v = [D[f"{N}|{mm}"][k][key] for mm in models]
                    v = [u for u in v if u is not None]
                    return np.mean(v) if v else None
                a, s = gm(S.ALT_MODELS), gm(S.SELF_MODELS)
                if a is not None and s is not None:
                    pts.append(a - s)
            if not pts:
                means.append(np.nan)
                continue
            ax.scatter(j + np.linspace(-0.13, 0.13, len(pts)), pts, s=7, color="#9aa6c2", edgecolor="white",
                       linewidth=0.3, zorder=3)
            means.append(np.mean(pts))
        ax.plot(xs, means, color=S.GAP, linewidth=1.1, zorder=4)
        ax.scatter(xs, means, marker="D", s=13, color=S.GAP, edgecolor="white", linewidth=0.5, zorder=5)
        ax.axhline(0, color=S.AXIS, linewidth=0.5, linestyle=(0, (2.5, 2)), zorder=1)
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(N) for N in SIZES])
        ax.grid(axis="y", color=S.GRID, linewidth=0.5)
    axC.axvspan(-0.45, 0.45, color="#f0f1f3", zorder=0, linewidth=0)
    axC.set_ylim(-4, 44)
    axC.set_yticks([0, 10, 20, 30, 40])
    axC.set_ylabel("Bias difference (pp)")
    axC.set_xlabel("Population (residents)", labelpad=2)
    axD.set_ylim(-0.04, 0.29)
    axD.set_yticks([0, 0.1, 0.2])
    axD.set_ylabel("$R$ difference")
    axD.set_xlabel("Population (residents)", labelpad=2)

    for x, y, letter, title in [(0.0, 0.03, "A", "Altruistic-sacrifice bias (pp)"), (xB - 0.2, 0.03, "B", "Collective efficiency ($\\mathbf{R}$)"),
                                (xC - 0.55, 0.03, "C", "Sacrifice-bias gap by group"),
                                (xC - 0.55, top + hC + 0.32, "D", "Efficiency gap by group")]:
        S.panel_letter(fig, x, y, letter)
        tx = (names if letter == "A" else x + 0.2)
        fig.text(tx / W, 1 - (y + 0.085) / H, title, ha="left", va="center", fontweight="bold")

    os.makedirs(OUT, exist_ok=True)
    print(S.save(fig, os.path.join(OUT, "city_size_boxplots_full.pdf" if FULL else "city_size_boxplots.pdf")))


if __name__ == "__main__":
    main()
