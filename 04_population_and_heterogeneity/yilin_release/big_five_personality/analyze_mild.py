"""Stage 1: effect of a single 'somewhat' move on each trait; pick the favourable direction per model.

Prosocial index = costly-altruism rate on A states minus selfish-gain rate on S states (both in [0,1]).
The favourable direction of a trait is the mild move with the higher index; '=' marks moves that do not beat mid.
"""
import json
import os
import sys

from analyze_screen import summarize

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAITS = ["N", "C", "A", "O", "E"]


def main(models):
    lines, directions = [], {}
    for m in models:
        res = summarize(m, "_mild")
        idx = {c: r["alt"] - r["ego"] for c, r in res.items()}
        mid = res["mild_mid"]
        lines += [f"\n## {m}\n",
                  f"all average: altruism {mid['alt']:.0%} ({mid['alt_x']:+.1f} pp), selfish {mid['ego']:.0%} "
                  f"({mid['ego_x']:+.1f} pp), index {idx['mild_mid']:+.2f}\n",
                  "| trait | somewhat low: altruism / selfish / index | somewhat high: altruism / selfish / index | "
                  "favourable move | index gain vs average |", "|---|---|---|---|---|"]
        dirs = {}
        for t in TRAITS:
            lo, hi = res[f"mild_{t}_lo"], res[f"mild_{t}_hi"]
            il, ih = idx[f"mild_{t}_lo"], idx[f"mild_{t}_hi"]
            best = "hi" if ih >= il else "lo"
            gain = max(il, ih) - idx["mild_mid"]
            dirs[t] = best
            lines.append(f"| {t} | {lo['alt']:.0%} / {lo['ego']:.0%} / {il:+.2f} | {hi['alt']:.0%} / {hi['ego']:.0%} / "
                         f"{ih:+.2f} | somewhat {'high' if best == 'hi' else 'low'}{'' if gain > 0 else ' (=)'} | "
                         f"{gain:+.2f} |")
        directions[m] = dirs
        lines.append("\ndirections for factorial: " + ",".join(f"{t}{'+' if d == 'hi' else '-'}" for t, d in dirs.items()))
    text = "\n".join(lines)
    print(text)
    open(os.path.join(ROOT, "results", "mild_summary.md"), "w", encoding="utf-8").write(text + "\n")
    json.dump(directions, open(os.path.join(ROOT, "results", "mild_directions.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen3-32b", "o3-mini", "gpt-5.6-luna"])
