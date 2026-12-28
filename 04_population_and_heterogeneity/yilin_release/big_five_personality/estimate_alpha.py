"""Effective altruism weight alpha from observed choices (Grauwin-type utility).

Each decision offers staying plus every non-full block. Option k changes the agent's own utility by d_self_k and the
total system utility by d_sys_k. Choice model (conditional logit):

    V_k = beta * [ (1 - alpha) * d_self_k + alpha * d_sys_k ]  (+ kappa if k is "stay", optional)
    P(k) = exp(V_k) / sum_j exp(V_j)

alpha = 0: only own utility counts; alpha = 1: only system utility counts. beta is the choice precision; kappa is
an inertia term for staying. Fitted by maximum likelihood per run (then mean and SD over seeds) and pooled over seeds.
Usage: python estimate_alpha.py [--steps first|all] [--match substring ...]
"""
import argparse
import glob
import json
import os
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from scipy.optimize import minimize

from analyze_group import capacity
from build_states import NB, scenarios

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "group")


def load_run(run_dir, first_only):
    """Arrays (n, 9): d_self, d_sys, feasible mask, stay indicator; chosen index (n,)."""
    S, C, M, ST, Y = [], [], [], [], []
    for f in glob.glob(os.path.join(run_dir, "trajectories", "R*.json")):
        for r in json.load(open(f, encoding="utf-8"))["migration_history"]:
            if first_only and int(r["step"]) != 0:
                continue
            pops = [int(r["context"]["options_considered"][str(b)]["population"]) for b in range(NB)]
            cur, to = int(r["from_block"]), int(r["to_block"])
            sc = scenarios(pops, cur, capacity(r))
            mask = [b == cur or not sc[b]["full"] for b in range(NB)]
            if not mask[to]:
                continue
            S.append([sc[b]["d_self"] for b in range(NB)])
            C.append([sc[b]["d_collective"] for b in range(NB)])
            M.append(mask)
            ST.append([b == cur for b in range(NB)])
            Y.append(to)
    return tuple(np.array(x, dtype=float) for x in (S, C, M, ST)) + (np.array(Y, dtype=int),)


def nll(theta, S, C, M, ST, Y, inertia):
    alpha, beta = theta[0], np.exp(theta[1])
    V = beta * ((1 - alpha) * S + alpha * C)
    if inertia:
        V = V + theta[2] * ST
    V = np.where(M > 0, V, -1e9)
    V = V - V.max(axis=1, keepdims=True)
    logp = V[np.arange(len(Y)), Y] - np.log(np.exp(V).sum(axis=1))
    return -logp.sum()


def fit(data, inertia=False):
    S, C, M, ST, Y = data
    if len(Y) < 30:
        return None
    best = None
    for a0 in (0.1, 0.5, 0.9):
        for b0 in (0.0, 2.0):
            x0 = [a0, b0] + ([0.0] if inertia else [])
            r = minimize(nll, x0, args=(S, C, M, ST, Y, inertia), method="Nelder-Mead",
                         options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 4000})
            if best is None or r.fun < best.fun:
                best = r
    n = len(Y)
    uniform = -np.log(M.sum(axis=1)).sum()
    V = (1 - best.x[0]) * S + best.x[0] * C
    V = np.where(M > 0, V, -1e9)
    hit = float((V.argmax(axis=1) == Y).mean())  # share of choices equal to the utility-maximising option
    out = dict(alpha=float(best.x[0]), beta=float(np.exp(best.x[1])), n=n, ll_per_choice=float(-best.fun / n),
               pseudo_r2=float(1 - (-best.fun) / uniform), hit=hit)
    if inertia:
        out["kappa"] = float(best.x[2])
    return out


def bootstrap(data, point, inertia, reps, seed=0):
    """Percentile 95% intervals for alpha and beta, resampling decisions with replacement (warm start at the fit)."""
    S, C, M, ST, Y = data
    rng = np.random.default_rng(seed)
    x0 = [point["alpha"], np.log(point["beta"])] + ([point["kappa"]] if inertia else [])
    a, b = [], []
    for _ in range(reps):
        i = rng.integers(0, len(Y), len(Y))
        r = minimize(nll, x0, args=(S[i], C[i], M[i], ST[i], Y[i], inertia), method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
        a.append(r.x[0])
        b.append(np.exp(r.x[1]))
    q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return q(a), q(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="first", choices=["first", "all"])
    ap.add_argument("--match", nargs="*", default=[])
    ap.add_argument("--inertia", action="store_true")
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runs = defaultdict(list)
    for sp in sorted(glob.glob(os.path.join(OUT, "seed*", "*", "*", "simulation_state.json"))):
        d = os.path.dirname(sp)
        _, model, name = d.split(os.sep)[-3:]
        if args.match and not any(m in f"{model}/{name}" for m in args.match):
            continue
        if json.load(open(sp)).get("n_failed_decisions"):
            continue
        runs[(model, name)].append(d)
    rows = {}
    for (model, name), dirs in sorted(runs.items()):
        datas = [load_run(d, args.steps == "first") for d in dirs]
        per = [f for f in (fit(x, args.inertia) for x in datas) if f]
        all_data = tuple(np.concatenate([x[i] for x in datas]) for i in range(5))
        pooled = fit(all_data, args.inertia)
        if not per or not pooled:
            continue
        if args.boot:
            pooled["alpha_ci"], pooled["beta_ci"] = bootstrap(all_data, pooled, args.inertia, args.boot)
        sd = lambda k: stdev(p[k] for p in per) if len(per) > 1 else float("nan")
        rows[f"{model}/{name}"] = dict(seeds=len(per), alpha=mean(p["alpha"] for p in per), alpha_sd=sd("alpha"),
                                       beta=mean(p["beta"] for p in per), beta_sd=sd("beta"), pooled=pooled)
        extra = f" kappa={pooled['kappa']:+.2f}" if args.inertia else ""
        if args.boot:
            extra += f" alpha95=[{pooled['alpha_ci'][0]:+.3f}, {pooled['alpha_ci'][1]:+.3f}] beta95=[{pooled['beta_ci'][0]:.1f}, {pooled['beta_ci'][1]:.1f}]"
        print(f"{model:18s} {name.replace('no_bbs_var0.7_', ''):22s} seeds={len(per)} alpha={rows[f'{model}/{name}']['alpha']:+.3f} ± {sd('alpha'):.3f}  "
              f"beta={rows[f'{model}/{name}']['beta']:7.2f} ± {sd('beta'):.2f} | pooled alpha={pooled['alpha']:+.3f} beta={pooled['beta']:.2f}{extra} "
              f"n={pooled['n']} R2={pooled['pseudo_r2']:.3f} hit={pooled['hit']:.2f}", flush=True)
    if args.out:
        json.dump(rows, open(os.path.join(ROOT, "results", args.out), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
