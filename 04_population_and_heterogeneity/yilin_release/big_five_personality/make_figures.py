"""Figures for the Big Five report (static PNG, light mode, reference palette slots 1-2)."""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze_group import OUT, analyze_run  # noqa: E402
from analyze_static import load, paired_diff  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "axes.unicode_minus": False,
})
MODELS = [("qwen3-8b", "Qwen3-8B（利他优化者）"), ("qwen3-32b", "Qwen3-32B（适应性利己者）")]
TRAITS = [("N", "神经质"), ("C", "尽责性"), ("A", "宜人性"), ("O", "开放性"), ("E", "外向性")]


def fig_static():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (m, title) in zip(axes, MODELS):
        rows = load(m)
        for i, (t, name) in enumerate(TRAITS):
            y = len(TRAITS) - 1 - i
            for dy, dil, color, lab in ((0.14, "A", BLUE, "利他选择率"), (-0.14, "S", ORANGE, "利己选择率")):
                est, lo, hi, _ = paired_diff(rows, f"text_{t}_high", f"text_{t}_low", dil)
                ax.plot([100 * lo, 100 * hi], [y + dy] * 2, color=color, lw=2, solid_capstyle="round")
                ax.plot(100 * est, y + dy, "o", ms=8, color=color, mec=SURF, mew=2,
                        label=lab if i == 0 else None)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(range(len(TRAITS)))
        ax.set_yticklabels([n for _, n in TRAITS][::-1])
        ax.set_xlim(-105, 105)
        ax.set_xlabel("高档 − 低档（百分点，95% 置信区间）")
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle("图 1  文字写法下各维度高、低两档的选择率差（100 个真实决策状态）", fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_static_effects.png"), dpi=200)


CONDS = [("none", "不写人格"), ("A-mid_text", "全部中等"), ("A-high_text", "全部高"), ("A-low_text", "全部低"),
         ("A-mix_text", "高低各半")]


def group_results():
    res = {}
    for m, _ in MODELS:
        for c, _ in CONDS:
            vals = []
            for seed in ("seed42", "seed43"):
                d = os.path.join(OUT, seed, m, f"no_bbs_var0.7_{c}")
                if os.path.exists(os.path.join(d, "simulation_state.json")):
                    vals.append(analyze_run(d))
            res[(m, c)] = vals
    return res


def fig_group(res):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True)
    for col, (m, title) in enumerate(MODELS):
        for row, (key, ylab, ylim) in enumerate((("poa", "PoA（越高越好）", (0.55, 1.03)),
                                                  ("gini", "人口 Gini（越低越均衡）", (-0.02, 0.48)))):
            ax = axes[row, col]
            for x, (c, _) in enumerate(CONDS):
                ys = [r[key] for r in res[(m, c)]]
                ax.plot([x - 0.08, x + 0.08][:len(ys)], ys, "o", ms=8, color=BLUE, mec=SURF, mew=2)
                if ys:
                    mean = sum(ys) / len(ys)
                    ax.plot([x - 0.25, x + 0.25], [mean] * 2, color=INK2, lw=2)
            hi = [r[key] for r in res[(m, "A-high_text")]]
            lo = [r[key] for r in res[(m, "A-low_text")]]
            blend = (sum(hi) / len(hi) + sum(lo) / len(lo)) / 2
            ax.plot(4.32, blend, "D", ms=7, mfc=SURF, mec=ORANGE, mew=2)
            ax.annotate("全高与全低的平均", (4.32, blend), xytext=(6, 0), textcoords="offset points",
                        fontsize=8, color=INK2, va="center")
            ax.set_ylim(*ylim)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 0:
                ax.set_title(title, fontsize=10, color=INK)
            ax.set_xticks(range(len(CONDS)))
            ax.set_xticklabels([n for _, n in CONDS], fontsize=9)
            ax.set_xlim(-0.5, 5.3)
    fig.suptitle("图 2  宜人性分布与集体结果（225 个 agent，每个条件 2 个 seed，横线为均值）",
                 fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_group_outcomes.png"), dpi=200)


ALL_CONDS = [("no_bbs", "none", "不写\n人格"), ("no_bbs", "A-mid_text", "全部\n中等"), ("no_bbs", "A-high_text", "全部\n高"),
             ("no_bbs", "A-low_text", "全部\n低"), ("no_bbs", "A-mix_text", "高低\n各半"), ("no_bbs", "human_text", "真人\n分布"),
             ("with_bbs", "A-mid_text", "中等\n+留言板"), ("with_bbs", "A-mix_text", "各半\n+留言板")]
MODELS3 = [("qwen3-8b", "Qwen3-8B"), ("deepseek-chat", "DeepSeek-V3"), ("qwen3-32b", "Qwen3-32B")]


def fig_overview():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for ax, (m, title) in zip(axes, MODELS3):
        for x, (board, c, _) in enumerate(ALL_CONDS):
            ys = []
            for d in glob.glob(os.path.join(OUT, "seed*", m, f"{board}_var0.7_{c}")):
                if os.path.exists(os.path.join(d, "simulation_state.json")):
                    ys.append(analyze_run(d)["poa"])
            jitter = [(-0.16 + 0.08 * i) for i in range(len(ys))]
            ax.plot([x + j for j in jitter], ys, "o", ms=5, color=BLUE, mec=SURF, mew=1, alpha=0.9)
            if ys:
                ax.plot([x - 0.3, x + 0.3], [sum(ys) / len(ys)] * 2, color=INK, lw=2)
        ax.axvspan(5.5, 7.5, color=GRID, alpha=0.35, lw=0)
        ax.set_xticks(range(len(ALL_CONDS)))
        ax.set_xticklabels([lab for _, _, lab in ALL_CONDS], fontsize=8)
        ax.set_ylim(0.55, 1.03)
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("PoA（1 为社会最优）")
    fig.suptitle("宜人性分布与集体福利：3 个模型 × 8 个条件，每个条件 5 个 seed（点），横线为均值；灰底为开启留言板",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_overview.png"), dpi=200)


if __name__ == "__main__":
    import sys
    if "overview" in sys.argv:
        fig_overview()
    else:
        fig_static()
        fig_group(group_results())
    print("saved to", FIG)
