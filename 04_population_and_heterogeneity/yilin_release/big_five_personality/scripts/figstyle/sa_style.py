"""Figure style for the LLM-society paper (Science Advances submission), 2026-11-24.

Arial throughout (the journal sets figure text in Helvetica or Arial), true size at the 6.5 in text width,
7.5 pt labels, bold upper-case panel letters as in Science journals. One palette for every figure:
the three models with positive baseline sacrifice bias in green, the seven others in vermilion,
board conditions in blue, no board in grey, and one sequential green scale for welfare recovery R.
"""
import os

import matplotlib
from matplotlib.colors import LinearSegmentedColormap

WIDTH = 6.5           # \textwidth of the manuscript (letter paper, 1 in margins)
FONT = "Arial"
SIZE = 7.5

INK = "#1f2326"
AXIS = "#4a4f55"
GRID = "#e6e8eb"
ALT = "#1a9873"       # positive baseline sacrifice bias (Qwen3-8B, Gemini-2.5-Pro, DeepSeek-Reasoner)
ALT_LIGHT = "#bfe6d6"
SELF = "#e0662b"      # the seven models with negative baseline sacrifice bias
SELF_LIGHT = "#f8d3bd"
BOARD = "#1f6fb4"
NOBOARD = "#8a9096"
HUMAN = "#b0479a"
MARL = "#6b6f75"
GAP = "#3b4a6b"       # between-group differences

R_CMAP = LinearSegmentedColormap.from_list(
    "recovery", ["#f2c19b", "#f7e4bd", "#d4eab4", "#7cc59a", "#16805f"])

# Display names and the paper's model order (Table S, Fig. 2): positive sacrifice bias ascending, then negative descending.
NAME = {
    "deepseek-reasoner": "DeepSeek-Reasoner", "gemini-2.5-pro": "Gemini-2.5-Pro", "qwen3-8b": "Qwen3-8B",
    "glm-4.7": "GLM-4.7", "gpt-5.6-terra": "GPT-5.6-Terra", "o3-mini": "o3-mini", "qwen3-32b": "Qwen3-32B",
    "claude-opus-4-6": "Claude-Opus-4.6", "claude-sonnet-4-6": "Claude-Sonnet-4.6", "gpt-5.6-luna": "GPT-5.6-Luna",
}
ALT_MODELS = ["deepseek-reasoner", "gemini-2.5-pro", "qwen3-8b"]
SELF_MODELS = ["glm-4.7", "gpt-5.6-terra", "o3-mini", "qwen3-32b", "claude-opus-4-6", "claude-sonnet-4-6",
               "gpt-5.6-luna"]
ORDER = ALT_MODELS + SELF_MODELS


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


def save(fig, path):
    base, _ = os.path.splitext(path)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=300)
    return base + ".pdf"
