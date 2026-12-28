"""Message-board figure: humans (N = 99) and LLM societies (N = 225) with and without the board
-> results/figures/fig_message_board.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
S = json.load(open(os.path.join(RES, "board_summary.json")))
HA = json.load(open(os.path.join(RES, "board_human_alpha.json")))
GROUPS = ["Human", "gemini-2.5-pro", "deepseek-reasoner", "qwen3-8b", "glm-4.7", "o3-mini", "claude-sonnet-4-6"]
NAME = {"Human": "Humans", "gemini-2.5-pro": "Gemini-2.5-Pro", "deepseek-reasoner": "DeepSeek-R", "qwen3-8b": "Qwen3-8B",
        "glm-4.7": "GLM-4.7", "o3-mini": "o3-mini", "claude-sonnet-4-6": "Claude-Sonnet-4.6"}
C0, C1 = "#9e9e9e", "#1565c0"


def get(g, b, k):
    return S[f"{g}|{'board' if b else 'no_board'}"][k]


fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
x = np.arange(len(GROUPS))
labels = [f"{NAME[g]}\n(n = {get(g, False, 'runs')})" for g in GROUPS]

a = ax[0]
for off, b, c, lab in ((-0.2, False, C0, "No board"), (0.2, True, C1, "Board")):
    v = [get(g, b, "poa") for g in GROUPS]
    a.bar(x + off, v, 0.4, color=c, label=lab)
a.set_ylim(0.85, 1.02)
a.axhline(0.937, color="k", lw=0.8, ls=":")
a.text(-0.6, 0.9385, "one empty block", fontsize=8, ha="left", va="bottom")
a.set_xticks(x, [NAME[g] for g in GROUPS], fontsize=8, rotation=20)
a.set_ylabel("PoA")
a.legend(fontsize=8, loc="upper right")
a.set_title("(a) Final PoA", loc="left", fontsize=10.5, fontweight="bold")

a = ax[1]
for i, g in enumerate(GROUPS):
    v0, v1 = get(g, False, "fit_first")["alpha"], get(g, True, "fit_first")["alpha"]
    a.annotate("", (i, v1), (i, v0), arrowprops=dict(arrowstyle="->", color=C1, lw=1.6))
    a.scatter([i], [v0], color=C0, s=40, zorder=3)
    a.scatter([i], [v1], color=C1, s=40, zorder=3)
lo, hi = HA["board"]["alpha95"]
a.errorbar([0.12], [HA["board"]["alpha"]], yerr=[[HA["board"]["alpha"] - lo], [0]], color=C1, capsize=3, lw=1)
lo0, hi0 = HA["no_board"]["alpha95"]
a.errorbar([-0.12], [HA["no_board"]["alpha"]], yerr=[[HA["no_board"]["alpha"] - lo0], [hi0 - HA["no_board"]["alpha"]]], color=C0, capsize=3, lw=1)
a.set_xticks(x, [NAME[g] for g in GROUPS], fontsize=8, rotation=20)
a.set_ylabel(r"Weight on system welfare $\alpha$ (first round)")
a.set_ylim(0, 0.9)
a.set_title(r"(b) Fitted $\alpha$ without and with the board", loc="left", fontsize=10.5, fontweight="bold")

a = ax[2]
for off, b, c in ((-0.2, False, C0), (0.2, True, C1)):
    v = [get(g, b, "runs_emptied") / get(g, b, "runs") for g in GROUPS]
    a.bar(x + off, v, 0.4, color=c)
    for xi, g, vi in zip(x, GROUPS, v):
        a.text(xi + off, vi + 0.02, f"{get(g, b, 'runs_emptied')}/{get(g, b, 'runs')}", ha="center", fontsize=7)
a.set_ylim(0, 1.12)
a.set_xticks(x, [NAME[g] for g in GROUPS], fontsize=8, rotation=20)
a.set_ylabel("Runs in which a block empties")
a.set_title("(c) Empty blocks", loc="left", fontsize=10.5, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(RES, "figures", "fig_message_board.png"), dpi=200)
