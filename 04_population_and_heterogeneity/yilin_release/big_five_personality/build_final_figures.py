"""Final figures for the summary: society size (10 models) and persona tuning (7 models).

Inputs (all in results/): run_summaries_all.json and small_summary_all.json (copied from the Mac mini),
alpha_first_round.json and alpha_mini_1014.json (alpha fits), cuc_size_summary.json (Qwen3-8B, N >= 45).
Outputs: results/figures/fig_society_size.png, results/figures/fig_persona_tuning.png, results/final_size_table.json,
results/final_tuning_table.json.
"""
import json
import os
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
NAMES = {"qwen3-8b": "Qwen3-8B", "gemini-2.5-pro": "Gemini-2.5-Pro", "deepseek-reasoner": "DeepSeek-Reasoner",
         "gpt-5.6-terra": "GPT-5.6-Terra", "glm-4.7": "GLM-4.7", "claude-opus-4-6": "Claude-Opus-4.6", "o3-mini": "o3-mini",
         "qwen3-32b": "Qwen3-32B", "gpt-5.6-luna": "GPT-5.6-Luna", "claude-sonnet-4-6": "Claude-Sonnet-4.6"}
ALTRUISTIC = ["qwen3-8b", "gemini-2.5-pro", "deepseek-reasoner"]
EGOISTIC = ["gpt-5.6-terra", "glm-4.7", "claude-opus-4-6", "o3-mini", "qwen3-32b", "gpt-5.6-luna", "claude-sonnet-4-6"]
SMALL = {4: "B4H2", 9: "B9H2", 8: "B4H4", 12: "B4H6", 18: "B9H4", 20: "B4H10"}
LARGE = {45: "_H10", 99: "_H22", 225: "", 450: "_H100"}
ORDER = [4, 9, 8, 12, 18, 20, 45, 99, 225, 450]
GREENS = ["#1b7f4f", "#39a96b", "#7fcf9b"]
WARM = ["#2f7fd8", "#7a5bbf", "#c7532f", "#d9902f", "#5d6b7e", "#b0478f", "#3aa6a6"]
MARK = ["o", "s", "^", "D", "v", "P", "X"]
CMAP = LinearSegmentedColormap.from_list("poa", ["#f6c79b", "#fbf3c4", "#bfe3a8", "#6fbf73"])


def load_alpha():
    """Alpha fits from both machines; where a condition was fitted on both, the fit with more seeds is kept."""
    a = json.load(open(os.path.join(RES, "alpha_first_round.json"), encoding="utf-8"))
    for k, v in json.load(open(os.path.join(RES, "alpha_mini_1014.json"), encoding="utf-8")).items():
        if k not in a or v.get("seeds", 0) >= a[k].get("seeds", 0):
            a[k] = v
    return a


def load_size():
    runs = json.load(open(os.path.join(RES, "run_summaries_all.json"), encoding="utf-8"))
    small = json.load(open(os.path.join(RES, "small_summary_all.json"), encoding="utf-8"))
    alpha = load_alpha()
    cuc = json.load(open(os.path.join(RES, "cuc_size_summary.json"), encoding="utf-8"))
    data = {}
    for m in ALTRUISTIC + EGOISTIC:
        data[m] = {}
        for n, key in SMALL.items():
            r = small[f"{m}/{key}"]
            a = r["alpha_first"]
            ok = "alpha" in a and a.get("conflict", 0) >= 100
            data[m][n] = dict(runs=r["seeds"], poa=r["poa"], opt=r["n_opt"] / r["seeds"], alt=r["excess"]["altruistic"] if n >= 18 else None,
                              alpha=a["alpha"] if ok else None, ci=a.get("alpha_ci") if ok else None)
        for n, suf in LARGE.items():
            if m == "qwen3-8b":
                r = cuc[str(n)]
                data[m][n] = dict(runs=r["runs"], poa=r["poa"], opt=r["n_opt"] / r["runs"], alt=r["altruistic"], alpha=r["alpha"], ci=r["alpha_ci"])
                continue
            name = f"no_bbs_var0.7_none{suf}"
            rs = [v for k, v in runs.items() if k.split("/")[1] == m and k.split("/")[2] == name and not v.get("n_failed")
                  and k.split("/")[0] in ("seed42", "seed43", "seed44", "seed45", "seed46")]
            p = alpha.get(f"{m}/{name}", {}).get("pooled", {})
            data[m][n] = dict(runs=len(rs), poa=mean(v["row"]["poa"] for v in rs), opt=mean(v["row"]["poa"] > 0.999 for v in rs),
                              alt=mean(v["row"]["altruistic"] for v in rs), alpha=p.get("alpha"), ci=p.get("alpha_ci"))
    return data


def size_figure(data):
    models = ALTRUISTIC + EGOISTIC
    fig = plt.figure(figsize=(11.4, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.38, wspace=0.22)
    ax = fig.add_subplot(gs[0, :])
    for i, m in enumerate(models):
        for j, n in enumerate(ORDER):
            d = data[m][n]
            x = j + (0.25 if j >= 2 else 0)
            ax.add_patch(Rectangle((x, i), 1, 1, facecolor=CMAP(float(min(1.0, max(0.0, (d["poa"] - 0.85) / 0.15)))), edgecolor="white", lw=1.5))
            ax.text(x + 0.5, i + 0.42, f"{d['poa']:.3f}", ha="center", va="center", fontsize=8.5, fontweight="bold" if d["opt"] > 0.999 else "normal", color="#1b2a1f")
            ax.text(x + 0.5, i + 0.78, f"{round(d['opt'] * 100)}%", ha="center", va="center", fontsize=6.5, color="#3d4a40")
    ax.set_xlim(0, len(ORDER) + 0.25)
    ax.set_ylim(len(models), 0)
    ax.set_xticks([j + 0.5 + (0.25 if j >= 2 else 0) for j in range(len(ORDER))], [str(n) for n in ORDER], fontsize=9)
    ax.set_yticks([i + 0.5 for i in range(len(models))], [NAMES[m] for m in models], fontsize=9)
    ax.axhline(len(ALTRUISTIC), color="#1b2a1f", lw=1.2)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Society size N", fontsize=9.5, labelpad=6)
    ax.text(1.0, len(models) + 0.35, "no costly option", ha="center", va="top", fontsize=8, color="#6b7585")
    fig.text(0.02, 0.965, "(a) PoA at convergence; small print: share of runs reaching the optimum", fontsize=10.5, fontweight="bold", ha="left", va="center")
    for s in ax.spines.values():
        s.set_visible(False)
    xs_n = [18, 20, 45, 99, 225, 450]
    for col, (key, ylabel, title) in enumerate((("alt", "Costly-altruism excess (pp)", "(b) Costly altruism"), ("alpha", r"Effective $\alpha$", r"(c) Effective $\alpha$"))):
        ax = fig.add_subplot(gs[1, col])
        ns = xs_n if key == "alt" else xs_n[1:]  # alpha is not estimated at N = 18
        for group, palette, ls, lw in ((ALTRUISTIC, GREENS, "-", 2.2), (EGOISTIC, WARM, "--", 1.3)):
            for i, m in enumerate(group):
                pts = [(x, data[m][n][key]) for x, n in enumerate(ns) if data[m][n][key] is not None]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=palette[i], marker=MARK[i], ms=4.5, lw=lw, ls=ls, label=NAMES[m])
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.set_xlabel("Society size N")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e8ec", lw=0.8)
        ax.set_axisbelow(True)
        if key == "alt":
            ax.axhline(0, color="#9aa3af", lw=0.8)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(bottom=0.12, left=0.14, right=0.98, top=0.9)
    out = os.path.join(RES, "figures", "fig_society_size.png")
    fig.savefig(out, dpi=200, facecolor="white")
    print("saved", out)


def load_tuning():
    runs = json.load(open(os.path.join(RES, "run_summaries_all.json"), encoding="utf-8"))
    alpha = load_alpha()
    order = ["gpt-5.6-luna", "gpt-5.6-terra", "glm-4.7", "claude-sonnet-4-6", "o3-mini", "qwen3-32b", "claude-opus-4-6"]
    out = {}
    for m in order:
        codes = ("O5", "O55", "O6") if m == "qwen3-32b" else ("A5", "A55", "A6")
        out[m] = {}
        for lab, name in zip(("none", "somewhat", "quite", "very"), ["none"] + [f"{c}_text" for c in codes]):
            rs = [v for k, v in sorted(runs.items()) if k.split("/")[1] == m and k.split("/")[2] == f"no_bbs_var0.7_{name}" and not v.get("n_failed")
                  and k.split("/")[0] in ("seed42", "seed43", "seed44", "seed45", "seed46")]
            p = alpha.get(f"{m}/no_bbs_var0.7_{name}", {}).get("pooled", {})
            out[m][lab] = dict(runs=len(rs), poa=[v["row"]["poa"] for v in rs], alt=[v["row"]["altruistic"] for v in rs],
                               alpha=p.get("alpha"), ci=p.get("alpha_ci"), n_alpha=alpha.get(f"{m}/no_bbs_var0.7_{name}", {}).get("seeds"))
    return out


def tuning_figure(t):
    labs = ["none", "somewhat", "quite", "very"]
    fig, axes = plt.subplots(3, len(t), figsize=(13.2, 6.6), sharex=True)
    for j, (m, d) in enumerate(t.items()):
        trait = "curious" if m == "qwen3-32b" else "warm"
        for i, (key, ylabel, ylim) in enumerate((("poa", "PoA", (0.84, 1.01)), ("alt", "Costly-altruism excess (pp)", (-32, 62)), ("alpha", r"Effective $\alpha$", (0, 0.8)))):
            ax = axes[i, j]
            if key == "alpha":
                xs = [x for x, l in enumerate(labs) if d[l]["alpha"] is not None]
                ys = [d[labs[x]]["alpha"] for x in xs]
                err = [[max(0, d[labs[x]]["alpha"] - d[labs[x]]["ci"][0]) for x in xs], [max(0, d[labs[x]]["ci"][1] - d[labs[x]]["alpha"]) for x in xs]]
                ax.errorbar(xs, ys, yerr=err, color="#2f7fd8", marker="o", ms=4.5, lw=1.6, capsize=2.5, elinewidth=1)
            else:
                for x, l in enumerate(labs):
                    v = d[l][key]
                    ax.plot([x + (k - (len(v) - 1) / 2) * 0.07 for k in range(len(v))], v, "o", ms=4, color="#2f7fd8", mec="white", mew=0.6, alpha=0.9)
                ax.plot(range(len(labs)), [mean(d[l][key]) for l in labs], color="#1b2a1f", lw=1.3)
                if key == "alt":
                    ax.axhline(0, color="#9aa3af", lw=0.8)
                else:
                    ax.axhline(1.0, color="#9aa3af", lw=0.8, ls="--")
            ax.set_ylim(*ylim)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e8ec", lw=0.8)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            else:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(f"{NAMES[m]}\n({trait})", fontsize=9.5)
            ax.set_xticks(range(len(labs)), labs, fontsize=8, rotation=30)
    fig.tight_layout()
    out = os.path.join(RES, "figures", "fig_persona_tuning.png")
    fig.savefig(out, dpi=200, facecolor="white")
    print("saved", out)


def main():
    size = load_size()
    json.dump(size, open(os.path.join(RES, "final_size_table.json"), "w"), indent=1)
    size_figure(size)
    t = load_tuning()
    json.dump(t, open(os.path.join(RES, "final_tuning_table.json"), "w"), indent=1)
    tuning_figure(t)
    for m, d in size.items():
        print(m, " ".join(f"{n}:{v['poa']:.3f}/{round(v['opt'] * 100)}%/" + ("-" if v["alt"] is None else f"{v['alt']:+.0f}") + "/" + ("-" if v["alpha"] is None else f"{v['alpha']:.2f}") + f"(n{v['runs']})" for n, v in d.items()))
    for m, d in t.items():
        print(m, " | ".join(f"{l}: n{v['runs']} {mean(v['poa']):.3f} {mean(v['alt']):+.1f}±{stdev(v['alt']) if len(v['alt']) > 1 else 0:.1f} a=" + ("-" if v["alpha"] is None else f"{v['alpha']:.2f}") for l, v in d.items()))


if __name__ == "__main__":
    main()
