"""Fig. 4 (main text): collective efficiency of heterogeneous populations, 225 residents, no board.

A: personality instructions given to part of the population (0% and 100% are the five-run strength conditions).
B, C: Gemini-2.5-Pro mixed with each self-oriented model, identities withheld or disclosed (three runs per cell).
Data: results/paper_tables.json (persona, share, mix). Output: paper_figures/2026-11-24/sa_fig_composition.{pdf,png}
"""
import json
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "figstyle"))
import sa_style as S  # noqa: E402

OUT = os.path.join(ROOT, "paper_figures", "2026-11-24")
BEST = {"gpt-5.6-terra": "quite", "gpt-5.6-luna": "very", "glm-4.7": "quite", "claude-sonnet-4-6": "quite",
        "o3-mini": "very", "qwen3-32b": "very", "claude-opus-4-6": "very"}
MODELS = ["gpt-5.6-terra", "gpt-5.6-luna", "glm-4.7", "claude-sonnet-4-6", "qwen3-32b", "o3-mini",
          "claude-opus-4-6"]
NORM = Normalize(0.6, 1.0)


def cell(d):
    return d["R"]["mean"], d["optimal"], d["runs"]


def load():
    T = json.load(open(os.path.join(ROOT, "results", "paper_tables.json")))
    A, B, C = {}, {}, {}
    for m in MODELS:
        lv = BEST[m]
        A[m] = [cell(T["persona"][m]["none"])] + [cell(T["share"][m][f"{lv}_p{p}"]) for p in (20, 40, 60, 80)] \
            + [cell(T["persona"][m][lv])]
        mix = T["mix"][f"mix__{m}__gemini-2.5-pro"]
        B[m] = [cell(mix[f"alt{p}"]) for p in (20, 40, 60, 80)]
        C[m] = [cell(mix[f"alt{p}_id"]) for p in (20, 40, 60, 80)]
    return A, B, C


def draw_panel(ax, data, xs, labels, show_rows, first=0):
    for i, m in enumerate(MODELS):
        y = len(MODELS) - 1 - i
        hit = next((x for x, (r, k, n) in list(zip(xs, data[m]))[first:] if k == n), None)
        if hit is not None:   # smallest tested share at which every run reached the optimum
            ax.add_patch(Rectangle((hit - 0.47, y - 0.47), 0.94, 0.94, fill=False, edgecolor=S.INK, linewidth=1.3,
                                   zorder=5))
        for x, (r, k, n) in zip(xs, data[m]):
            rgb = S.R_CMAP(NORM(r))
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=rgb, edgecolor="white", linewidth=1.2))
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            tc = "white" if lum < 0.55 else S.INK
            full = k == n
            ax.text(x, y + 0.2, f"{k}/{n}", ha="center", va="center", fontsize=5.0, color=tc, alpha=0.9)
            ax.text(x, y - 0.13, f"{r:.2f}", ha="center", va="center", fontsize=6.8, color=tc,
                    fontweight="bold" if full else "normal")
    ax.set_xlim(xs[0] - 0.55, xs[-1] + 0.55)
    ax.set_ylim(-0.55, len(MODELS) - 0.45)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([S.NAME[m] for m in reversed(MODELS)] if show_rows else [])
    ax.tick_params(length=0, pad=2.5)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    S.use()
    A, B, C = load()
    cw, ch = 0.31, 0.245                     # cell size in inches
    left, top, bottom = 0.95, 0.27, 0.36
    W, H = S.WIDTH, top + 7 * ch + bottom
    fig = plt.figure(figsize=(W, H))

    def axes(x0, ncols_span):
        return fig.add_axes([x0 / W, bottom / H, ncols_span * cw / W, 7 * ch / H])

    xa = [0, 1.18, 2.18, 3.18, 4.18, 5.36]   # gaps set the 0% and 100% references apart
    spanA = xa[-1] - xa[0] + 1.1
    axA = axes(left, spanA)
    draw_panel(axA, A, xa, ["0", "20", "40", "60", "80", "100"], True, first=1)
    xb = [0, 1, 2, 3]
    xB0 = left + spanA * cw + 0.24
    axB = axes(xB0, 4.1)
    draw_panel(axB, B, xb, ["20", "40", "60", "80"], False)
    xC0 = xB0 + 4.1 * cw + 0.12
    axC = axes(xC0, 4.1)
    draw_panel(axC, C, xb, ["20", "40", "60", "80"], False)

    ylab = (bottom - 0.185) / H
    fig.text((left + spanA * cw / 2) / W, ylab, "Residents with personality instructions (%)", ha="center",
             va="top", color=S.INK)
    mid = (xB0 + xC0 + 4.1 * cw) / 2
    fig.text(mid / W, ylab, "Gemini-2.5-Pro residents (%)", ha="center", va="top", color=S.INK)
    for x0, letter, title in [(0.0, "A", "Personality instructions"), (xB0 - 0.03, "B", "Identities withheld"),
                              (xC0 - 0.03, "C", "Identities disclosed")]:
        S.panel_letter(fig, x0, 0.035, letter)
        fig.text((x0 + 0.17) / W, 1 - 0.115 / H, title, ha="left", va="center", fontsize=S.SIZE,
                 fontweight="bold")

    cx = xC0 + 4.1 * cw + 0.14
    cax = fig.add_axes([cx / W, bottom / H, 0.075 / W, 7 * ch / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=S.R_CMAP), cax=cax, ticks=[0.6, 0.7, 0.8, 0.9, 1.0])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.5)
    cb.set_label("Recovery ratio $R$", labelpad=3)

    os.makedirs(OUT, exist_ok=True)
    print(S.save(fig, os.path.join(OUT, "sa_fig_composition.pdf")))
    for name, D in (("A", A), ("B", B), ("C", C)):
        for m in MODELS:
            print(name, S.NAME[m], " ".join(f"{r:.3f}({k}/{n})" for r, k, n in D[m]))


if __name__ == "__main__":
    main()
