"""Full-cohort numbers behind the supplementary size figures (fig:size_mechanisms).

Per model and population (N = 18, 45, 99, 225, 450, nine-block city, no board): mean R over runs and mean
altruistic-sacrifice bias over runs with at least one sacrifice opportunity; N = 18 from the small-city runs,
N >= 45 from the group runs, Qwen3-8B N >= 45 from its local deployment (cuc_check). Vacancy events and refills for
all ten models from the decision logs. Writes results/size_full_cohort.json and prints group means for checking.
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "figstyle"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import sa_style as S  # noqa: E402
from check_vacancies import run as vac_run  # noqa: E402

SIZES = [18, 45, 99, 225, 450]
NAME = {18: "no_bbs_var0.7_none_B9H4", 45: "no_bbs_var0.7_none_H10", 99: "no_bbs_var0.7_none_H22",
        225: "no_bbs_var0.7_none", 450: "no_bbs_var0.7_none_H100"}
CAP = {18: 4, 45: 10, 99: 22, 225: 50, 450: 100}


def source(n, m):
    if n <= 20:
        return "small"
    return "cuc_check" if m == "qwen3-8b" else "group"


def main():
    recs = []
    for f in ("paper_metrics_macbook.json", "paper_metrics_mini.json"):
        recs += json.load(open(os.path.join(ROOT, "results", f)))
    out = {}
    for n in SIZES:
        for m in S.ORDER:
            seen = {}
            for r in recs:
                if r["source"] == source(n, m) and r["N"] == n and r["model"] == m and r["name"] == NAME[n]:
                    seen.setdefault(r["seed"], r)
            Rs = [r["R"] for r in seen.values()]
            bs = [r["groups"]["all"]["bias"]["altruistic"] for r in seen.values()
                  if r["groups"]["all"]["opp"].get("altruistic", 0) > 0]
            out[f"{n}|{m}"] = {"runs": len(Rs), "R": sum(Rs) / len(Rs), "bias": sum(bs) / len(bs) if bs else None,
                               "opt": sum(1 for x in Rs if x > 0.9999)}
    vac = {}
    for n in SIZES:
        tot = ref = runs = 0
        for m in S.ORDER:
            src = source(n, m)
            base = os.path.join(ROOT, "results", src, "seed*", m, NAME[n], "step_log.json")
            for p in sorted(glob.glob(base)):
                ev, _ = vac_run(p, CAP[n])
                runs += 1
                tot += len(ev)
                ref += sum(e[1] for e in ev)
        vac[n] = {"runs": runs, "vacancies": tot, "refilled": ref}
    json.dump({"models": out, "vacancies": vac}, open(os.path.join(ROOT, "results", "size_full_cohort.json"), "w"),
              indent=1)
    for n in SIZES:
        def gm(models, k):
            v = [out[f"{n}|{m}"][k] for m in models if out[f"{n}|{m}"][k] is not None]
            return sum(v) / len(v)
        print(n, "R alt %.3f self %.3f" % (gm(S.ALT_MODELS, "R"), gm(S.SELF_MODELS, "R")),
              "bias alt %+.1f self %+.1f" % (gm(S.ALT_MODELS, "bias"), gm(S.SELF_MODELS, "bias")),
              "runs", sum(out[f"{n}|{m}"]["runs"] for m in S.ORDER), "vac", vac[n])


if __name__ == "__main__":
    main()
