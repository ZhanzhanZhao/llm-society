"""Stage 2: 2^5 factorial of 'somewhat' moves. Main effects, interactions, and selection for group validation.

Index = costly-altruism rate (A states) - selfish-gain rate (S states).
Benchmarks: no persona, all-average, and the single-trait 'very' personas from the earlier screen.
"""
import itertools
import json
import os
import re
import sys

import numpy as np

from analyze_screen import summarize

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAITS = ["N", "C", "A", "O", "E"]


def moved(cond):
    return re.findall(r"([NCAOE][+-])", cond.replace("combo_", ""))


def analyze(model):
    res = summarize(model, "_combo")
    rows = []
    for c, r in res.items():
        mv = moved(c)
        rows.append(dict(cond=c, moves=mv, k=len(mv), alt=r["alt"], ego=r["ego"], alt_x=r["alt_x"], ego_x=r["ego_x"],
                         idx=r["alt"] - r["ego"], stay=r["stay"]))
    X, y, names = [], [], ["const"] + TRAITS + [a + "x" + b for a, b in itertools.combinations(TRAITS, 2)]
    for r in rows:
        on = {m[0] for m in r["moves"]}
        x = [1.0] + [float(t in on) for t in TRAITS] + [float(a in on and b in on)
                                                        for a, b in itertools.combinations(TRAITS, 2)]
        X.append(x)
        y.append(r["idx"])
    coef = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
    effects = dict(zip(names, coef))
    base = next(r for r in rows if r["k"] == 0)
    singles = {r["moves"][0][0]: r["idx"] - base["idx"] for r in rows if r["k"] == 1}
    for r in rows:
        r["additive"] = base["idx"] + sum(singles[m[0]] for m in r["moves"])
        r["synergy"] = r["idx"] - r["additive"]
    return rows, effects, base


def main(models):
    screen = {m: summarize(m, "_screen") for m in models}
    L, picks = [], {}
    for m in models:
        rows, eff, base = analyze(m)
        rows.sort(key=lambda r: (-r["idx"], r["k"]))
        none, bench = screen[m]["none"], {k: v for k, v in screen[m].items() if k in ("scr_A6", "scr_O6")}
        L += [f"\n## {m}\n",
              f"- no persona: altruism {none['alt']:.0%} ({none['alt_x']:+.1f} pp), selfish {none['ego']:.0%}, "
              f"index {none['alt'] - none['ego']:+.2f}",
              f"- all average: altruism {base['alt']:.0%} ({base['alt_x']:+.1f} pp), selfish {base['ego']:.0%}, "
              f"index {base['idx']:+.2f}"]
        for k, v in bench.items():
            L.append(f"- single trait 'very' ({k[4:]}): altruism {v['alt']:.0%} ({v['alt_x']:+.1f} pp), selfish "
                     f"{v['ego']:.0%}, index {v['alt'] - v['ego']:+.2f}")
        L += ["\nMain effects on the index (one 'somewhat' move, averaged over the other traits):\n",
              "| " + " | ".join(TRAITS) + " |", "|" + "---|" * 5,
              "| " + " | ".join(f"{eff[t]:+.2f}" for t in TRAITS) + " |"]
        inter = sorted(((k, v) for k, v in eff.items() if "x" in k), key=lambda kv: -abs(kv[1]))[:4]
        L.append("\nLargest pairwise interactions: " + ", ".join(f"{k} {v:+.2f}" for k, v in inter))
        L += ["\nBest combinations by number of traits moved:\n",
              "| traits moved | best combination | altruism (A states) | excess pp | selfish (S states) | excess pp | "
              "index | additive prediction | synergy |", "|---|---|---|---|---|---|---|---|---|"]
        for k in range(1, 6):
            cand = [r for r in rows if r["k"] == k]
            b = max(cand, key=lambda r: r["idx"])
            L.append(f"| {k} | {''.join(b['moves'])} | {b['alt']:.0%} | {b['alt_x']:+.1f} | {b['ego']:.0%} | "
                     f"{b['ego_x']:+.1f} | {b['idx']:+.2f} | {b['additive']:+.2f} | {b['synergy']:+.2f} |")
        L += ["\nAll 32 combinations (sorted by index):\n",
              "| combination | traits moved | altruism | excess pp | selfish | excess pp | stay | index |",
              "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {''.join(r['moves']) or 'none'} | {r['k']} | {r['alt']:.0%} | {r['alt_x']:+.1f} | {r['ego']:.0%} | "
                     f"{r['ego_x']:+.1f} | {r['stay']:.0%} | {r['idx']:+.2f} |")
        # Selection rule (constraint added 2026-10-03 after stage-1 data showed the index alone rewards
        # personas that simply stay put): a persona qualifies only if costly-altruism excess is positive.
        ok = [r for r in rows if r["k"] >= 1 and r["alt_x"] > 0]
        L.append(f"\nCombinations with positive costly-altruism excess: {len(ok)} of 31")
        chosen = set()
        if ok:
            chosen.add("mild" + "".join(max(ok, key=lambda r: (r["idx"], -r["k"]))["moves"]))
            small = [r for r in ok if r["k"] <= 2]
            if small:
                chosen.add("mild" + "".join(max(small, key=lambda r: r["idx"])["moves"]))
        picks[m] = sorted(chosen)
        L.append("Selected for group validation: " + (", ".join(picks[m]) if picks[m] else
                                                      "none (no mild combination in this design flips the sign)"))
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "results", "combo_summary.md"), "w", encoding="utf-8").write(text + "\n")
    json.dump(picks, open(os.path.join(ROOT, "results", "combo_picks.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen3-32b", "o3-mini", "gpt-5.6-luna"])
