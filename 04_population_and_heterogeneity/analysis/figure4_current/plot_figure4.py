"""Draw Figure 4 from recomputed cell means, using the manuscript's original style.

Adapted from fig_composition.py and figstyle/sa_style.py in the Yilin release.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import findfont
from matplotlib.patches import Rectangle

try:
    findfont("Arial", fallback_to_default=False)
    FONT = "Arial"
except ValueError:
    FONT = "DejaVu Sans"
SIZE = 7.5
WIDTH = 6.5
INK = "#1f2326"
AXIS = "#4a4f55"
GRID = "#e6e8eb"
R_CMAP = LinearSegmentedColormap.from_list(
    "recovery", ["#f2c19b", "#f7e4bd", "#d4eab4", "#7cc59a", "#16805f"])

NAME = {
    "deepseek-reasoner": "DeepSeek-Reasoner", "gemini-2.5-pro": "Gemini-2.5-Pro", "qwen3-8b": "Qwen3-8B",
    "glm-4.7": "GLM-4.7", "gpt-5.6-terra": "GPT-5.6-Terra", "o3-mini": "o3-mini", "qwen3-32b": "Qwen3-32B",
    "claude-opus-4-6": "Claude-Opus-4.6", "claude-sonnet-4-6": "Claude-Sonnet-4.6", "gpt-5.6-luna": "GPT-5.6-Luna",
}

def use():
    matplotlib.rcParams.update({
        "font.family": FONT, "font.size": SIZE, "mathtext.fontset": "custom",
        "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "legend.frameon": False, "legend.fontsize": SIZE, "legend.handletextpad": 0.4,
        "lines.linewidth": 1.1, "lines.markersize": 3.5,
        "savefig.pad_inches": 0.02, "figure.dpi": 150,
    })


def panel_letter(fig, x, y, letter):
    """Bold upper-case panel letter, positioned in figure inches from the top-left corner."""
    w, h = fig.get_size_inches()
    fig.text(x / w, 1 - y / h, letter, fontsize=SIZE + 2, fontweight="bold", ha="left", va="top")


MODELS = ["gpt-5.6-terra", "gpt-5.6-luna", "glm-4.7", "claude-sonnet-4-6", "qwen3-32b", "o3-mini",
          "claude-opus-4-6"]
NORM = Normalize(0.6, 1.0)


def draw_panel(ax, data, xs, labels, show_rows, first=0):
    for i, m in enumerate(MODELS):
        y = len(MODELS) - 1 - i
        hit = next((x for x, (r, k, n) in list(zip(xs, data[m]))[first:] if k == n), None)
        if hit is not None:   # smallest tested share at which every run reached the optimum
            ax.add_patch(Rectangle((hit - 0.47, y - 0.47), 0.94, 0.94, fill=False, edgecolor=INK, linewidth=1.3,
                                   zorder=5))
        for x, (r, k, n) in zip(xs, data[m]):
            rgb = R_CMAP(NORM(r))
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=rgb, edgecolor="white", linewidth=1.2))
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            tc = "white" if lum < 0.55 else INK
            full = k == n
            ax.text(x, y + 0.2, f"{k}/{n}", ha="center", va="center", fontsize=5.0, color=tc, alpha=0.9)
            ax.text(x, y - 0.13, f"{r:.2f}", ha="center", va="center", fontsize=6.8, color=tc,
                    fontweight="bold" if full else "normal")
    ax.set_xlim(xs[0] - 0.55, xs[-1] + 0.55)
    ax.set_ylim(-0.55, len(MODELS) - 0.45)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([NAME[m] for m in reversed(MODELS)] if show_rows else [])
    ax.tick_params(length=0, pad=2.5)
    for s in ax.spines.values():
        s.set_visible(False)


def plot(cells, out):
    use()
    indexed = {(c["panel"], c["model"], c["share"]): (c["R_mean"], c["optimal"], c["runs"])
               for c in cells}
    def panel_data(panel, shares):
        return {model: [indexed[panel, model, share] for share in shares] for model in MODELS}

    A = panel_data("A", (0, 20, 40, 60, 80, 100))
    B = panel_data("B", (20, 40, 60, 80))
    C = panel_data("C", (20, 40, 60, 80))
    cw, ch = 0.31, 0.245                     # cell size in inches
    left, top, bottom = 0.95, 0.27, 0.36
    W, H = WIDTH, top + 7 * ch + bottom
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
             va="top", color=INK)
    mid = (xB0 + xC0 + 4.1 * cw) / 2
    fig.text(mid / W, ylab, "Gemini-2.5-Pro residents (%)", ha="center", va="top", color=INK)
    for x0, letter, title in [(0.0, "A", "Personality instructions"), (xB0 - 0.03, "B", "Identities withheld"),
                              (xC0 - 0.03, "C", "Identities disclosed")]:
        panel_letter(fig, x0, 0.035, letter)
        fig.text((x0 + 0.17) / W, 1 - 0.115 / H, title, ha="left", va="center", fontsize=SIZE,
                 fontweight="bold")

    cx = xC0 + 4.1 * cw + 0.14
    cax = fig.add_axes([cx / W, bottom / H, 0.075 / W, 7 * ch / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=R_CMAP), cax=cax, ticks=[0.6, 0.7, 0.8, 0.9, 1.0])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.5)
    cb.set_label("Recovery ratio $R$", labelpad=3)

    fig.savefig(out / "sa_fig_composition.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "sa_fig_composition.png", dpi=300)
    plt.close(fig)
