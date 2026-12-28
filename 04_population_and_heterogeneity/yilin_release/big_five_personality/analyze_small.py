"""Summary of the very small societies in results/small/: PoA, G_pop, excess choice, alpha and beta per map.

Same definitions as the 9-block analysis (excess choice in the advisor's convention, alpha from the conditional
logit in estimate_alpha.py), written for any number of blocks. Output: results/small_summary.md and .json.
"""
import glob
import json
import os
from collections import defaultdict
from statistics import mean, stdev

import numpy as np

from estimate_alpha import bootstrap, fit

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "small")
EPS = 1e-9
CATS = {"altruistic": lambda s, c: s < -EPS and c > EPS, "win_win": lambda s, c: s > EPS and c > EPS,
        "egoistic": lambda s, c: s > EPS and c < -EPS, "lose_lose": lambda s, c: s < -EPS and c < -EPS}


def u(rho):
    return 2 * rho if rho <= 0.5 else 1.5 - rho


def welfare(pops, cap):
    return sum(p * u(p / cap) for p in pops)


def gini(pops):
    n, tot = len(pops), sum(pops)
    return sum(abs(a - b) for a in pops for b in pops) / (2 * n * tot)


def options(pops, cur, cap):
    """{block: (d_self, d_sys, full)} for moving one resident from cur; staying is (0, 0)."""
    base_self, base_sys, out = u(pops[cur] / cap), welfare(pops, cap), {}
    for b in range(len(pops)):
        if b == cur:
            out[b] = (0.0, 0.0, False)
            continue
        new = list(pops)
        new[cur] -= 1
        new[b] += 1
        out[b] = (u(new[b] / cap) - base_self, welfare(new, cap) - base_sys, pops[b] >= cap)
    return out


def analyze_run(run_dir, nb, cap):
    init = [0] * nb
    for a in json.load(open(os.path.join(run_dir, "agents_init.json"), encoding="utf-8")):
        init[int(a["residence"])] += 1
    final = list(init)
    acc = {k: [0, 0.0, 0] for k in CATS}
    rows = {"first": [], "all": []}
    for f in glob.glob(os.path.join(run_dir, "trajectories", "R*.json")):
        hist = sorted(json.load(open(f, encoding="utf-8"))["migration_history"], key=lambda r: r["step"])
        final[int(hist[0]["from_block"])] -= 1
        final[int(hist[-1]["to_block"])] += 1
        for r in hist:
            pops = [int(r["context"]["options_considered"][str(b)]["population"]) for b in range(nb)]
            cur, to = int(r["from_block"]), int(r["to_block"])
            opt = options(pops, cur, cap)
            strict = {b: v for b, v in opt.items() if b != cur and not v[2] and abs(v[0]) > EPS and abs(v[1]) > EPS}
            if to == cur or to in strict:
                for k, pred in CATS.items():
                    ks = [b for b, v in strict.items() if pred(v[0], v[1])]
                    if ks:
                        acc[k][0] += to in ks
                        acc[k][1] += len(ks) / (len(strict) + 1)
                        acc[k][2] += 1
            mask = [b == cur or not opt[b][2] for b in range(nb)]
            if mask[to]:
                rec = ([opt[b][0] for b in range(nb)], [opt[b][1] for b in range(nb)], mask,
                       [b == cur for b in range(nb)], to,
                       any((v[0] < -EPS and v[1] > EPS) or (v[0] > EPS and v[1] < -EPS) for b, v in opt.items() if mask[b]))
                rows["all"].append(rec)
                if int(r["step"]) == 0:
                    rows["first"].append(rec)
    st = json.load(open(os.path.join(run_dir, "simulation_state.json")))
    return dict(init=init, final=final, poa0=welfare(init, cap) / sum(init), poa=welfare(final, cap) / sum(final),
                gini=gini(final), steps=st.get("last_completed_step", 0) + 1, failed=st.get("n_failed_decisions", 0) or 0,
                excess={k: (100 * (o - e) / n if n else None) for k, (o, e, n) in acc.items()},
                opp={k: n for k, (o, e, n) in acc.items()}, rows=rows)


def alpha_fit(recs, boot=200):
    """alpha, beta with bootstrap intervals; None when too few decisions put own and system utility in conflict."""
    conflict = sum(r[5] for r in recs)
    if conflict < 20:
        return dict(n=len(recs), conflict=conflict)
    data = tuple(np.array([r[i] for r in recs], dtype=float) for i in range(4)) + (np.array([r[4] for r in recs], dtype=int),)
    p = fit(data)
    if not p:
        return dict(n=len(recs), conflict=conflict)
    p["alpha_ci"], p["beta_ci"] = bootstrap(data, p, False, boot)
    p["conflict"] = conflict
    return p


def main():
    from run_small import MAPS
    names = {"qwen3-8b": "Qwen3-8B", "gemini-2.5-pro": "Gemini-2.5-Pro", "deepseek-reasoner": "DeepSeek-Reasoner", "gpt-5.6-luna": "GPT-5.6-Luna",
             "glm-4.7": "GLM-4.7", "claude-sonnet-4-6": "Claude-Sonnet-4.6", "o3-mini": "o3-mini", "qwen3-32b": "Qwen3-32B",
             "gpt-5.6-terra": "GPT-5.6-Terra", "claude-opus-4-6": "Claude-Opus-4.6"}
    runs = defaultdict(list)
    for sp in sorted(glob.glob(os.path.join(OUT, "seed*", "*", "*", "simulation_state.json"))):
        d = os.path.dirname(sp)
        _, model, name = d.split(os.sep)[-3:]
        key = name.rsplit("_", 1)[1]
        nb, cap, _ = MAPS[key]
        a = analyze_run(d, nb, cap)
        if not a["failed"]:
            runs[(model, key)].append(a)
    ms = lambda xs, f="{:.3f}": (f.format(mean(xs)) + " ± " + f.format(stdev(xs)).lstrip("+")) if len(xs) > 1 else (f.format(xs[0]) if xs else "–")
    out, lines = {}, ["| model | map | blocks | N | seeds | PoA start | PoA | PoA=1 | G_pop | alpha (first round) | alpha (all rounds) | beta | conflict decisions | altruistic | win-win | egoistic | lose-lose |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for model in names:
        for key, (nb, cap, pops) in MAPS.items():
            rs = runs.get((model, key))
            if not rs:
                continue
            first = alpha_fit([r for a in rs for r in a["rows"]["first"]])
            allr = alpha_fit([r for a in rs for r in a["rows"]["all"]])
            ex = {k: [a["excess"][k] for a in rs if a["excess"][k] is not None] for k in CATS}
            row = dict(blocks=nb, H=cap, N=sum(pops), seeds=len(rs), poa0=rs[0]["poa0"], poa=mean(a["poa"] for a in rs),
                       poa_sd=stdev(a["poa"] for a in rs) if len(rs) > 1 else 0.0, n_opt=sum(a["poa"] > 0.999 for a in rs),
                       gini=mean(a["gini"] for a in rs), steps=mean(a["steps"] for a in rs), alpha_first=first, alpha_all=allr,
                       excess={k: (mean(v) if v else None) for k, v in ex.items()},
                       excess_sd={k: (stdev(v) if len(v) > 1 else None) for k, v in ex.items()},
                       finals=sorted({tuple(sorted(a["final"], reverse=True)) for a in rs}))
            out[f"{model}/{key}"] = row
            af = lambda p: f"{p['alpha']:.2f} [{p['alpha_ci'][0]:.2f}, {p['alpha_ci'][1]:.2f}]" if "alpha" in p else "–"
            lines.append(f"| {names[model]} | {key} | {nb} | {row['N']} | {len(rs)} | {row['poa0']:.3f} | {ms([a['poa'] for a in rs])} | {row['n_opt']}/{len(rs)} | "
                         f"{ms([a['gini'] for a in rs])} | {af(first)} | {af(allr)} | {(format(allr['beta'], '.1f') if 'beta' in allr else '–')} | "
                         f"{first['conflict']} / {allr['conflict']} | " + " | ".join(ms(ex[k], "{:+.1f}") for k in CATS) + " |")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(ROOT, "results", "small_summary.md"), "w", encoding="utf-8").write(text + "\n")
    json.dump(out, open(os.path.join(ROOT, "results", "small_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
