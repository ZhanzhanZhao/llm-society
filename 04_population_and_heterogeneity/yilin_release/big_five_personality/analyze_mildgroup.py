"""Group validation of mild multi-trait personas vs no persona and single-trait benchmarks (N=225, no board)."""
import json
import os

from analyze_tune_size import cell, row

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = {"qwen3-32b": ["O6", "OA6"], "o3-mini": ["A5", "A6"], "gpt-5.6-luna": ["A5", "A6"]}


def main():
    picks = json.load(open(os.path.join(ROOT, "results", "combo_picks.json")))
    L = ["# Mild multi-trait personas: group validation (N=225, no board, 5 seeds)\n",
         "| model / persona | n | PoA | G_pop | Altruistic (pp) | Win-Win (pp) | Egoistic (pp) |", "|---|---|---|---|---|---|---|"]
    for m, conds in picks.items():
        L.append(row(f"{m} no persona", cell(m, "no_bbs_var0.7_none")))
        for b in BENCH.get(m, []):
            L.append(row(f"{m} single trait {b}", cell(m, f"no_bbs_var0.7_{b}_text")))
        for c in conds:
            L.append(row(f"{m} {c}", cell(m, f"no_bbs_var0.7_{c}_text")))
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "results", "mild_group_summary.md"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
