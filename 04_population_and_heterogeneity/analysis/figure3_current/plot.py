"""Figure 3 renderer, adapted from the authors' fig_size_heat.py and sa_style.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np


INK, AXIS, GRID = "#1f2326", "#4a4f55", "#e6e8eb"
BIAS = LinearSegmentedColormap.from_list("bias", ["#d9622b", "#f2c19b", "#f7f2e6", "#a6d8b8", "#16805f"])
RECOVERY = LinearSegmentedColormap.from_list("recovery", ["#f2c19b", "#f7e4bd", "#d4eab4", "#7cc59a", "#16805f"])
BIAS_NORM, R_NORM = Normalize(-40, 40), Normalize(0.6, 1.0)


def lum(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def plot(cells, gaps, means, output):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    face = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in fonts)
    font_size = 7.5 if face != "DejaVu Sans" else 6.65
    plt.rcParams.update({
        "font.family": face, "font.size": font_size, "mathtext.fontset": "custom",
        "mathtext.rm": face, "mathtext.it": f"{face}:italic", "mathtext.bf": f"{face}:bold",
        "pdf.fonttype": 42, "ps.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2,
        "ytick.major.pad": 2, "axes.labelpad": 2.5, "axes.grid": False, "grid.color": GRID,
        "grid.linewidth": 0.5, "figure.dpi": 150,
    })
    sizes = [row["population"] for row in means]
    values = {(row["population"], row["model"]): row for row in cells}
    models = [r for r in cells if r["population"] == sizes[0]]
    nx, n = len(sizes), len(models)
    cw, ch = 0.33, 0.245
    names, gap, top, bottom = 1.12, 0.14, 0.27, 0.60
    hmap = (n + 0.25) * ch
    W, H = 6.5, top + hmap + bottom
    fig = plt.figure(figsize=(W, round(H, 2)))
    xA, xB = names, names + nx * cw + gap
    axA, axB = [fig.add_axes([x / W, bottom / H, nx * cw / W, hmap / H]) for x in (xA, xB)]
    for ax in (axA, axB):
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_ylim(n - 0.25, -0.5)
        ax.set_xticks(range(nx), labels=sizes)
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, pad=2.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Population (residents)", labelpad=2)
    for i, model in enumerate(models):
        y = i + (0.25 if i >= 3 else 0)
        for j, N in enumerate(sizes):
            cell = values[N, model["model"]]
            bias = cell["mean_bias_pp"]
            color = "#eceef0" if bias is None else BIAS(BIAS_NORM(bias))
            axA.add_patch(Rectangle((j - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=1.1))
            if bias is None:
                axA.text(j, y, "–", ha="center", va="center", fontsize=6.6, color="#8a9096")
            else:
                axA.text(j, y, f"{bias:+.0f}".replace("-", "−"), ha="center", va="center",
                         fontsize=6.8, color="white" if lum(color) < 0.5 else INK)
            R, k = cell["mean_R"], cell["optimum_runs"]
            color = RECOVERY(R_NORM(R))
            axB.add_patch(Rectangle((j - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=1.1))
            tc = "white" if lum(color) < 0.55 else INK
            axB.text(j, y - 0.2, f"{k}/5", ha="center", va="center", fontsize=5, color=tc, alpha=0.9)
            axB.text(j, y + 0.13, f"{R:.2f}", ha="center", va="center", fontsize=6.8, color=tc,
                     fontweight="bold" if k == 5 else "normal")
        color = "#1a9873" if model["main_bias_group"] == "positive" else "#e0662b"
        fig.text((names - 0.09) / W, (bottom + hmap - (y + 0.5) * ch) / H,
                 model["model_label"], ha="right", va="center")
        fig.patches.append(Rectangle(((names - 0.055) / W, (bottom + hmap - (y + 0.95) * ch) / H),
                                     0.024 / W, 0.9 * ch / H, transform=fig.transFigure,
                                     color=color, linewidth=0))

    for x, cmap, norm, ticks in [(xA, BIAS, BIAS_NORM, [-40, -20, 0, 20, 40]),
                                 (xB, RECOVERY, R_NORM, [0.6, 0.7, 0.8, 0.9, 1.0])]:
        cax = fig.add_axes([(x + 0.1) / W, 0.155 / H, (nx * cw - 0.2) / W, 0.065 / H])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                          orientation="horizontal", ticks=ticks)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=1.8, width=0.5, pad=1.2, labelsize=6.2)
        cb.ax.set_xticklabels([f"{t:g}".replace("-", "−") for t in ticks])

    xC = xB + nx * cw + 0.62
    wC, hC = W - xC - 0.04, (hmap - 0.62) / 2
    axC, axD = [fig.add_axes([xC / W, y / H, wC / W, hC / H]) for y in (bottom + hC + 0.62, bottom)]
    xs = np.arange(nx)
    for ax, key in [(axC, "bias_gap_pp"), (axD, "R_gap")]:
        for j, N in enumerate(sizes):
            pts = [r[key] for r in gaps if r["population"] == N and r[key] is not None]
            if pts:
                ax.scatter(j + np.linspace(-0.13, 0.13, len(pts)), pts, s=7, color="#9aa6c2",
                           edgecolor="white", linewidth=0.3, zorder=3)
        line = np.array([r["mean_" + key] for r in means], dtype=float)
        ax.plot(xs, line, color="#3b4a6b", linewidth=1.1, zorder=4)
        ax.scatter(xs, line, marker="D", s=13, color="#3b4a6b", edgecolor="white",
                   linewidth=0.5, zorder=5)
        ax.axhline(0, color=AXIS, linewidth=0.5, linestyle=(0, (2.5, 2)), zorder=1)
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_xticks(xs, labels=sizes)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_xlabel("Population (residents)", labelpad=2)
    axC.axvspan(-0.45, 0.45, color="#f0f1f3", zorder=0, linewidth=0)
    axC.set_ylim(-5, 60)
    axC.set_yticks([0, 20, 40, 60])
    axC.set_ylabel("Bias difference (pp)")
    axD.set_ylim(-0.04, 0.34)
    axD.set_yticks([0, 0.1, 0.2, 0.3])
    axD.set_ylabel("$R$ difference")
    for x, y, letter, title in [
        (0, 0.03, "A", "Altruistic-sacrifice bias (pp)"),
        (xB - 0.2, 0.03, "B", r"Collective efficiency ($\mathbf{R}$)"),
        (xC - 0.55, 0.03, "C", "Sacrifice-bias gap by group"),
        (xC - 0.55, top + hC + 0.32, "D", "Efficiency gap by group"),
    ]:
        fig.text(x / W, 1 - y / H, letter, fontsize=9.5, fontweight="bold", ha="left", va="top")
        tx = names if letter == "A" else x + 0.2
        fig.text(tx / W, 1 - (y + 0.085) / H, title, ha="left", va="center", fontweight="bold")
    fig.savefig(output / "city_size_boxplots.pdf", metadata={"CreationDate": None})
    fig.savefig(output / "city_size_boxplots.png", dpi=300)
    plt.close(fig)
