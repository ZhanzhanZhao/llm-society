"""Run-level recovery and sacrifice bias for the population-size figure (Fig. 3).

Selection as in the Supplementary text: N=18 uses seeds 44, 45, 47, 51, 52; every other size seeds 42-46.
Sizes 9 and 18 come from the small-city runs; N>=45 from the group runs, except Qwen3-8B, whose N>=45 series
ran on the local deployment (cuc_check). Writes results/size_runs_fig3.json and prints the group gaps.
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "figstyle"))
import sa_style as S  # noqa: E402

SEEDS = {18: [44, 45, 47, 51, 52]}
SIZES = [9, 18, 45, 99, 225, 450]
NAME = {9: "no_bbs_var0.7_none_B9H2", 18: "no_bbs_var0.7_none_B9H4", 45: "no_bbs_var0.7_none_H10",
        99: "no_bbs_var0.7_none_H22", 225: "no_bbs_var0.7_none", 450: "no_bbs_var0.7_none_H100"}


def source(n, model):
    if n <= 20:
        return "small"
    return "cuc_check" if model == "qwen3-8b" else "group"


def main():
    recs = []
    for f in ("paper_metrics_macbook.json", "paper_metrics_mini.json"):
        recs += json.load(open(os.path.join(ROOT, "results", f)))
    idx = {}
    for r in recs:
        idx.setdefault((r["source"], r["N"], r["model"], r["seed"], r["name"]), r)
    out = {}
    for n in SIZES:
        for m in S.ORDER:
            rows = []
            for s in SEEDS.get(n, [42, 43, 44, 45, 46]):
                r = idx.get((source(n, m), n, m, f"seed{s}", NAME[n]))
                if r is None:
                    sys.exit(f"missing run: N={n} {m} seed{s}")
                b = r["groups"]["all"]["bias"].get("altruistic")
                opp = r["groups"]["all"]["opp"].get("altruistic", 0)
                rows.append({"seed": s, "R": r["R"], "bias": None if (b is None or opp == 0 or
                                                                      (isinstance(b, float) and math.isnan(b))) else b,
                             "final": r["final"]})
            out[f"{n}|{m}"] = rows
    json.dump(out, open(os.path.join(ROOT, "results", "size_runs_fig3.json"), "w"), indent=1)

    for n in SIZES:
        seeds = SEEDS.get(n, [42, 43, 44, 45, 46])
        gR, gB = [], []
        for i, _ in enumerate(seeds):
            def gm(models, key):
                v = [out[f"{n}|{m}"][i][key] for m in models]
                v = [x for x in v if x is not None]
                return sum(v) / len(v) if v else None
            ra, rs = gm(S.ALT_MODELS, "R"), gm(S.SELF_MODELS, "R")
            ba, bs = gm(S.ALT_MODELS, "bias"), gm(S.SELF_MODELS, "bias")
            gR.append(ra - rs)
            gB.append(None if ba is None or bs is None else ba - bs)
        mR = sum(gR) / len(gR)
        vb = [x for x in gB if x is not None]
        mB = sum(vb) / len(vb) if vb else None
        print(f"N={n:3d} R gap mean {mR:.3f}  seeds {[round(x, 3) for x in gR]}  bias gap mean "
              f"{'-' if mB is None else round(mB, 1)}")
        for m in S.ORDER:
            rr = out[f"{n}|{m}"]
            print(f"   {S.NAME[m]:18s} R {[round(x['R'], 3) for x in rr]}  bias "
                  f"{[None if x['bias'] is None else round(x['bias'], 1) for x in rr]}")


if __name__ == "__main__":
    main()
