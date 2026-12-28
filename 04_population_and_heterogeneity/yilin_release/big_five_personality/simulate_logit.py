"""Rule agents that follow the fitted choice model: each decision picks stay or a non-full block with probability
proportional to exp(beta * [(1 - alpha) * d_self + alpha * d_sys]). Same starting maps, random order per step and
convergence rule (3 steps with >= 90% staying, at most 12 steps) as the LLM runs.

  python simulate_logit.py models  -> results/logit_models.json  (each model's fitted alpha, beta at N = 225)
  python simulate_logit.py phase   -> results/logit_phase.json   (alpha grid x N at fixed beta values)
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")


def init_pops(N):
    small = {8: (4, [3, 2, 2, 1]), 12: (6, [5, 3, 2, 2]), 18: (4, [2, 2, 2, 3, 1, 1, 3, 3, 1]), 20: (10, [8, 6, 3, 3])}
    if N in small:
        cap, pops = small[N]
        return cap, np.array(pops)
    tag = {45: "_H10", 99: "_H22", 225: "", 450: "_H100"}[N]
    agents = json.load(open(os.path.join(ROOT, "sim", "agent_initialization", f"citizens_var0.7{tag}.json")))
    return 2 * N // 9, np.bincount([int(a["residence"]) for a in agents], minlength=9)


def u(x):
    return np.where(x <= 0.5, 2 * x, 1.5 - x)


def run(N, alpha, beta, seed, max_steps=12, gamma=0.0):
    rng = np.random.default_rng(seed)
    cap, pops = init_pops(N)
    pops = pops.copy()
    home = np.repeat(np.arange(len(pops)), pops)
    quiet = []
    for _ in range(max_steps):
        if len(quiet) >= 3 and all(q >= 0.9 for q in quiet[-3:]):
            break
        stays = 0
        for i in rng.permutation(N):
            c = home[i]
            welfare = pops * u(pops / cap)
            ok = pops < cap
            ok[c] = True
            d_self = u((pops + 1) / cap) - u(pops[c] / cap)
            d_sys = (pops + 1) * u((pops + 1) / cap) - welfare + (pops[c] - 1) * u((pops[c] - 1) / cap) - welfare[c]
            d_self[c] = d_sys[c] = 0.0
            v = beta * ((1 - alpha) * d_self + alpha * d_sys)
            v[c] += gamma
            v[~ok] = -np.inf
            p = np.exp(v - v.max())
            k = rng.choice(len(pops), p=p / p.sum())
            if k == c:
                stays += 1
            else:
                pops[c] -= 1
                pops[k] += 1
                home[i] = k
        quiet.append(stays / N)
    poa = float((pops * u(pops / cap)).sum() / N)
    return poa, int((pops == 0).sum())


def cell(args):
    N, alpha, beta, reps = args[:4]
    gamma = args[4] if len(args) > 4 else 0.0
    out = [run(N, alpha, beta, 1000 * s + 7, gamma=gamma) for s in range(reps)]
    return dict(N=N, alpha=alpha, beta=beta, gamma=gamma, reps=reps, poa=float(np.mean([o[0] for o in out])),
                opt=float(np.mean([o[0] > 0.999 for o in out])), empty=float(np.mean([o[1] > 0 for o in out])))


NS = [8, 12, 18, 20, 45, 99, 225, 450]


def fitted():
    a = json.load(open(os.path.join(RES, "alpha_first_round.json")))
    a.update(json.load(open(os.path.join(RES, "alpha_mini_1014.json"))))
    par = {m: (a[f"{m}/no_bbs_var0.7_none"]["pooled"]["alpha"], a[f"{m}/no_bbs_var0.7_none"]["pooled"]["beta"])
           for m in ["gemini-2.5-pro", "deepseek-reasoner", "gpt-5.6-terra", "glm-4.7", "claude-opus-4-6", "o3-mini",
                     "qwen3-32b", "gpt-5.6-luna", "claude-sonnet-4-6"]}
    par["qwen3-8b"] = (0.36, 14.3)  # CUC deployment, first-round fit at N = 225
    return par


def main():
    mode = sys.argv[1]
    if mode == "models":
        par = fitted()
        jobs = [(N, al, be, 200) for al, be in par.values() for N in NS]
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(cell, jobs))
        out = {m: {str(r["N"]): r for r in res if (r["alpha"], r["beta"]) == ab} for m, ab in par.items()}
        json.dump(out, open(os.path.join(RES, "logit_models.json"), "w"), indent=1)
    elif mode == "models_gamma":
        import paper_tables as PT
        T = PT.main()["size"]
        par = {m: (T[m][225]["alpha"]["mean"], T[m][225]["beta"]["mean"], T[m][225]["gamma"]["mean"])
               for m in ["gemini-2.5-pro", "deepseek-reasoner", "gpt-5.6-terra", "glm-4.7", "claude-opus-4-6", "o3-mini",
                         "qwen3-32b", "gpt-5.6-luna", "claude-sonnet-4-6", "qwen3-8b"]}
        jobs = [(N, al, be, 200, ga) for al, be, ga in par.values() for N in NS]
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(cell, jobs))
        out = {m: dict(params=dict(zip(("alpha", "beta", "gamma"), p)),
                       cells={str(r["N"]): r for r in res if (r["alpha"], r["beta"], r["gamma"]) == p}) for m, p in par.items()}
        json.dump(out, open(os.path.join(RES, "logit_models_gamma.json"), "w"), indent=1)
    else:
        alphas = [round(x, 2) for x in np.arange(0, 0.71, 0.05)]
        jobs = [(N, al, be, 100) for be in (15.0, 50.0) for al in alphas for N in NS]
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(cell, jobs))
        json.dump(res, open(os.path.join(RES, "logit_phase.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
