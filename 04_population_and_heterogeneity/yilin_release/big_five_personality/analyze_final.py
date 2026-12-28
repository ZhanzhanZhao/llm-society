"""Final summary across 5 seeds x 3 models: mean effect, heterogeneity, cost sharing, human distribution, board."""
import glob
import json
import os
from collections import defaultdict
from statistics import mean, pstdev

from analyze_group import OUT, analyze_run

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["qwen3-8b", "deepseek-chat", "qwen3-32b"]


def collect():
    runs = defaultdict(dict)  # (model, board, cond) -> {seed: result}
    for sp in glob.glob(os.path.join(OUT, "seed*", "*", "*", "simulation_state.json")):
        d = os.path.dirname(sp)
        seed, model, name = d.split(os.sep)[-3:]
        board = "bbs" if name.startswith("with_bbs") else "none"
        cond = name.split("var0.7_")[1].replace("A-", "").replace("_text", "")
        runs[(model, board, cond)][seed] = analyze_run(d)
    return runs


def ms(xs, f="{:.3f}"):
    return (f.format(mean(xs)) + (" ± " + f.format(pstdev(xs)) if len(xs) > 1 else "")) if xs else "–"


def paired(a, b, key):
    seeds = sorted(set(a) & set(b))
    return [a[s][key] - b[s][key] for s in seeds]


def cost_share(rs):
    """Pooled over seeds: share of altruistic acts by high-A agents, rates, mean final utility by type."""
    agg = {lab: defaultdict(float) for lab in ("high", "low")}
    for r in rs.values():
        for a in r["agents"]:
            if a["label"] in agg:
                g = agg[a["label"]]
                g["n"] += 1
                g["altru"] += a["altru"]
                g["selfish"] += a["selfish"]
                g["u"] += a["final_u"]
    tot = agg["high"]["altru"] + agg["low"]["altru"]
    return dict(high_share=agg["high"]["altru"] / tot if tot else float("nan"),
                altru_high=agg["high"]["altru"], altru_low=agg["low"]["altru"],
                selfish_high=agg["high"]["selfish"], selfish_low=agg["low"]["selfish"],
                u_high=agg["high"]["u"] / agg["high"]["n"], u_low=agg["low"]["u"] / agg["low"]["n"])


def corr(x, y):
    mx, my = mean(x), mean(y)
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


def human_individual(rs):
    """Pooled agents in human-distribution societies: A score vs behaviour; top vs bottom third by A."""
    ags = [a for r in rs.values() for a in r["agents"] if a["big_five"]]
    A = [a["big_five"]["Agreeableness"] for a in ags]
    out = {"n_agents": len(ags), "r_A_altru": corr(A, [a["altru"] for a in ags]),
           "r_A_selfish": corr(A, [a["selfish"] for a in ags])}
    srt = sorted(ags, key=lambda a: a["big_five"]["Agreeableness"])
    k = len(srt) // 3
    lo, hi = srt[:k], srt[-k:]
    out.update(selfish_per100_lowA=100 * mean(a["selfish"] for a in lo),
               selfish_per100_highA=100 * mean(a["selfish"] for a in hi),
               altru_per100_lowA=100 * mean(a["altru"] for a in lo),
               altru_per100_highA=100 * mean(a["altru"] for a in hi))
    for t in ("Neuroticism", "Conscientiousness", "Openness", "Extraversion"):
        T = [a["big_five"][t] for a in ags]
        out[f"r_{t[0]}_selfish"] = corr(T, [a["selfish"] for a in ags])
        out[f"r_{t[0]}_altru"] = corr(T, [a["altru"] for a in ags])
    return out


def main():
    runs = collect()
    L = ["# Final summary (5 seeds per cell unless noted)\n",
         "## Macro outcomes, no message board\n",
         "| model | none | mid | high | low | mix | human |", "|---|---|---|---|---|---|---|"]
    for key, lab in (("poa", "PoA"), ("gini", "G_pop")):
        for m in MODELS:
            cells = [ms([r[key] for r in runs[(m, "none", c)].values()]) +
                     f" (n={len(runs[(m, 'none', c)])})" for c in ("none", "mid", "high", "low", "mix", "human")]
            L.append(f"| {m} {lab} | " + " | ".join(cells) + " |")

    L.append("\n## Key contrasts (PoA; seed-paired where possible)\n")
    L.append("| model | high − low | mix − mid (per seed) | mix − avg(high, low) | high − none | low − none |")
    L.append("|---|---|---|---|---|---|")
    summary = {}
    for m in MODELS:
        g = lambda c, k="poa": [r[k] for r in runs[(m, "none", c)].values()]  # noqa: E731
        if not all(g(c) for c in ("none", "mid", "high", "low", "mix")):
            continue
        hl = mean(g("high")) - mean(g("low"))
        mm = paired(runs[(m, "none", "mix")], runs[(m, "none", "mid")], "poa")
        blend = mean(g("mix")) - (mean(g("high")) + mean(g("low"))) / 2
        L.append(f"| {m} | {hl:+.3f} | {mean(mm):+.3f} (seeds: {', '.join(f'{x:+.3f}' for x in mm)}) | "
                 f"{blend:+.3f} | {mean(g('high')) - mean(g('none')):+.3f} | {mean(g('low')) - mean(g('none')):+.3f} |")
        summary[m] = dict(high_low=hl, mix_mid=mean(mm), blend=blend)

    L.append("\n## Cost sharing inside mixed societies (pooled over seeds)\n")
    L.append("| model | board | high-A share of altruistic acts | altruistic acts high / low | selfish gains high / low |"
             " mean final utility high / low |")
    L.append("|---|---|---|---|---|---|")
    for m in MODELS:
        for board in ("none", "bbs"):
            rs = runs.get((m, board, "mix"))
            if rs:
                c = cost_share(rs)
                L.append(f"| {m} | {board} | {c['high_share']:.0%} | {c['altru_high']:.0f} / {c['altru_low']:.0f} | "
                         f"{c['selfish_high']:.0f} / {c['selfish_low']:.0f} | {c['u_high']:.3f} / {c['u_low']:.3f} |")

    L.append("\n## Message board (PoA / G_pop)\n")
    L.append("| model | mid no board | mid board | mix no board | mix board |")
    L.append("|---|---|---|---|---|")
    for m in MODELS:
        cell = lambda b, c: (ms([r["poa"] for r in runs[(m, b, c)].values()]) + " / " +  # noqa: E731
                             ms([r["gini"] for r in runs[(m, b, c)].values()]) + f" (n={len(runs[(m, b, c)])})")
        L.append(f"| {m} | {cell('none', 'mid')} | {cell('bbs', 'mid')} | {cell('none', 'mix')} | {cell('bbs', 'mix')} |")

    L.append("\n## Human-distribution societies: individual Agreeableness vs behaviour (pooled agents)\n")
    for m in MODELS:
        rs = runs.get((m, "none", "human"))
        if rs:
            h = human_individual(rs)
            L.append(f"- {m}: n={h['n_agents']}; r(A, selfish gains)={h['r_A_selfish']:+.2f}, "
                     f"r(A, altruistic acts)={h['r_A_altru']:+.2f}; selfish gains per 100 agents, lowest vs highest "
                     f"third of A: {h['selfish_per100_lowA']:.0f} vs {h['selfish_per100_highA']:.0f}; altruistic acts "
                     f"per 100: {h['altru_per100_lowA']:.0f} vs {h['altru_per100_highA']:.0f}; other traits r(selfish): "
                     f"N {h['r_N_selfish']:+.2f}, C {h['r_C_selfish']:+.2f}, O {h['r_O_selfish']:+.2f}, "
                     f"E {h['r_E_selfish']:+.2f}")
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "results", "final_summary.md"), "w", encoding="utf-8").write(text + "\n")
    json.dump(summary, open(os.path.join(ROOT, "results", "final_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
