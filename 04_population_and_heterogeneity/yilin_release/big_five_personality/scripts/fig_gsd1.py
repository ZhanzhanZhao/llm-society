"""Fig. 2 (main text): choice bias, fitted weight alpha and recovery R for ten models, humans and MARL, GSD 1.

Values: means and sample SD from Supplementary Table tab:gsd1_measures (panels A and B), parsed from the
manuscript source given as the first argument. Output: paper_figures/2026-11-24/gsd1_cooperation.{pdf,png}
"""
import os
import re
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "figstyle"))
import sa_style as S  # noqa: E402

OUT = os.path.join(ROOT, "paper_figures", "2026-11-24")
COLS = ["R", "alpha", "sac", "ww", "ego", "ll"]
NUM = r"\$([+\-]?\d+\.\d+)(?:\\,\\pm\\,(\d+\.\d+))?(?:\^\{\*\})?\$"


def parse(tex):
    s = open(tex, encoding="utf-8").read()
    a = s.index(r"\label{tab:gsd1_measures}")
    b = s.index(r"\TableSAlphaSensitivityRows", a)
    body = s[a:b]
    pa, pb = body.split(r"\textbf{B. With message board}")
    out = {}
    for cond, part in (("noboard", pa), ("board", pb)):
        for line in part.splitlines():
            name = line.split("&")[0].strip()
            vals = re.findall(NUM, line)
            if len(vals) == 6:
                out[(cond, name)] = {c: (float(m), float(sd) if sd else None) for c, (m, sd) in zip(COLS, vals)}
    return out


def main():
    S.use()
    T = parse(sys.argv[1])
    rows = [S.NAME[m] for m in S.ORDER] + ["Human", "RL (MARL)"]
    labels = [S.NAME[m] for m in S.ORDER] + ["Human", "MARL"]
    n = len(rows)
    rh = 0.215
    top, bottom = 0.62, 0.40
    H = top + n * rh + 0.10 + bottom
    names = 1.10
    panels = [("sac", "Altruistic\nsacrifice", (-42, 52), [-40, -20, 0, 20, 40]),
              ("ww", "Win–win", (-22, 68), [0, 30, 60]),
              ("ego", "Egoistic\ngain", (-82, 32), [-60, -30, 0, 30]),
              ("alpha", None, (0, 1.0), [0, 0.5, 1.0]),
              ("R", None, (0.3, 1.06), [0.4, 0.7, 1.0])]
    widths = [1.00, 1.00, 1.00, 0.74, 0.80]
    gaps = [0.08, 0.08, 0.26, 0.16]
    fig = plt.figure(figsize=(S.WIDTH, H))
    x = names
    axes = []
    yvals = {r: n - 1 - i - (0.35 if i >= 10 else 0.0) for i, r in enumerate(rows)}
    for k, (key, title, lim, ticks) in enumerate(panels):
        ax = fig.add_axes([x / S.WIDTH, bottom / H, widths[k] / S.WIDTH, (n * rh + 0.10) / H])
        axes.append(ax)
        x += widths[k] + (gaps[k] if k < len(gaps) else 0)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([(f"{t:+g}" if key in ("sac", "ww", "ego") and t != 0 else f"{t:g}").replace("-", "\u2212")
                            for t in ticks])
        ax.set_ylim(-0.95, n - 0.45)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.axhspan(-0.95, 1.2, color="#f3f4f6", zorder=0, linewidth=0)       # reference rows
        ax.axhline(n - 3 - 0.5, color="#c3c8cd", linewidth=0.5, zorder=1)    # three-model group above
        if key in ("sac", "ww", "ego"):
            ax.axvline(0, color=S.INK, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
        hum = T[("noboard", "Human")][key][0]
        ax.axvline(hum, color=S.HUMAN, linewidth=0.7, linestyle=(0, (1, 1.4)), zorder=1)
        if title:
            ax.set_title(title, fontsize=S.SIZE, pad=3, linespacing=0.95)
        for r in rows:
            y = yvals[r]
            nb, bd = T.get(("noboard", r)), T.get(("board", r))
            pts = []
            for cond, d, dy in (("noboard", nb, -0.13), ("board", bd, 0.13)):
                if d is None or d[key][0] is None:
                    continue
                m, sd = d[key]
                if r == "RL (MARL)" and cond == "board":
                    continue
                pts.append((m, y + dy))
                if sd:
                    ax.errorbar(m, y + dy, xerr=sd, fmt="none", ecolor=S.NOBOARD if cond == "noboard" else S.BOARD,
                                elinewidth=0.6, capsize=1.3, capthick=0.6, zorder=2)
                if cond == "noboard":
                    ax.scatter(m, y + dy, s=15, facecolor="white", edgecolor="#5d636a", linewidth=0.9, zorder=4)
                else:
                    ax.scatter(m, y + dy, s=14, marker="s", color=S.BOARD, edgecolor="white", linewidth=0.3, zorder=4)
            if len(pts) == 2:
                ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color="#aab0b6", linewidth=0.6, zorder=3)
    axes[1].set_xlabel("Choice bias (pp)")
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(fig.transFigure, axes[0].transData)
    from matplotlib.patches import Rectangle
    alt_names = [S.NAME[m] for m in S.ALT_MODELS]
    self_names = [S.NAME[m] for m in S.SELF_MODELS]
    for r, lab in zip(rows, labels):
        fig.text((names - 0.12) / S.WIDTH, yvals[r], lab, ha="right", va="center", color=S.INK, transform=tr)
        if r in alt_names or r in self_names:
            fig.patches.append(Rectangle(((names - 0.085) / S.WIDTH, yvals[r] - 0.42), 0.024 / S.WIDTH, 0.84,
                                         transform=tr, color=S.ALT if r in alt_names else S.SELF, linewidth=0))
    # panel letters and headings
    yh = 0.07
    xA, xB, xC = names, names + sum(widths[:3]) + sum(gaps[:3]), names + sum(widths[:4]) + sum(gaps[:4])
    for xx, letter, title in ((0.0, "A", "Choice bias"), (xB - 0.18, "B", r"Weight $\mathbf{\alpha}$"),
                              (xC - 0.14, "C", r"Recovery $\mathbf{R}$")):
        S.panel_letter(fig, xx, yh - 0.035, letter)
        fig.text((xx + 0.19) / S.WIDTH, 1 - (yh + 0.08) / H, title, ha="left", va="center", fontweight="bold")
    handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#5d636a",
                      markeredgewidth=0.9, markersize=4.2, label="Without message board"),
               Line2D([], [], marker="s", linestyle="none", color=S.BOARD, markersize=4.0, label="With message board"),
               Line2D([], [], color=S.HUMAN, linewidth=0.8, linestyle=(0, (1, 1.4)), label="Human, without board")]
    fig.legend(handles=handles, loc="center", ncol=3, bbox_to_anchor=((names + 2.2) / S.WIDTH, 1 - 0.30 / H),
               columnspacing=1.4, handlelength=1.6)
    os.makedirs(OUT, exist_ok=True)
    print(S.save(fig, os.path.join(OUT, "gsd1_cooperation.pdf")))
    for r in rows:
        print(r, {c: (T.get(("noboard", r)) or {}).get(c, (None,))[0] for c in ("R", "alpha", "sac")},
              {c: (T.get(("board", r)) or {}).get(c, (None,))[0] for c in ("R", "alpha", "sac")})


if __name__ == "__main__":
    main()
