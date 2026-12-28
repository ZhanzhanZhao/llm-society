"""Per-run metrics in the definitions of the paper's Evaluation Protocol (experiment.tex).

  R      = (U - s U_opt) / (U_opt - s U_opt), s = 1 / (1 + sqrt(1/3)); U_opt = N for every map used here
  E_C    = choice bias per category, all recorded rounds, strict menus, stay kept as an option
  alpha  = first-round conditional logit z = beta [dU_ind + alpha (dU_sys - dU_ind)] + gamma 1{stay},
           0 <= alpha <= 1, 0 <= beta <= 1e4, -30 <= gamma <= 30, full feasible menu
Metrics are computed for the whole run and, in mixed or partly prompted societies, for each agent subgroup
(model or persona label). Writes results/paper_metrics_<host>.json.
Usage: python paper_metrics.py <host tag> [--workers N]
"""
import argparse
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
EPS = 1e-9
S_REF = 1 / (1 + np.sqrt(1 / 3))
CATS = {"altruistic": lambda s, c: s < -EPS and c > EPS, "win_win": lambda s, c: s > EPS and c > EPS,
        "egoistic": lambda s, c: s > EPS and c < -EPS, "lose_lose": lambda s, c: s < -EPS and c < -EPS}


def u(rho):
    return 2 * rho if rho <= 0.5 else 1.5 - rho


def welfare(pops, cap):
    return sum(p * u(p / cap) for p in pops)


def options(pops, cur, cap):
    base_self, base_sys, out = u(pops[cur] / cap), welfare(pops, cap), []
    for b in range(len(pops)):
        if b == cur:
            out.append((0.0, 0.0, False))
            continue
        new = list(pops)
        new[cur] -= 1
        new[b] += 1
        out.append((u(new[b] / cap) - base_self, welfare(new, cap) - base_sys, pops[b] >= cap))
    return out


def nll(theta, D, O, M, ST, Y):
    a, b, g = theta
    V = b * (D + a * (O - D)) + g * ST
    V = np.where(M, V, -1e12)
    V = V - V.max(axis=1, keepdims=True)
    return -(V[np.arange(len(Y)), Y] - np.log(np.exp(V).sum(axis=1))).sum()


def fit_alpha(recs):
    """recs: list of (d_ind, d_sys, mask, stay, chosen, conflict). None when fewer than 10 decisions offer a conflict."""
    if sum(r[5] for r in recs) < 10:
        return None
    D, O, M, ST = (np.array([r[i] for r in recs], dtype=float) for i in range(4))
    M = M > 0
    Y = np.array([r[4] for r in recs])
    best = None
    for a0 in (0.1, 0.4, 0.8):
        for b0 in (5.0, 50.0):
            for g0 in (0.0, 1.0):
                r = minimize(nll, [a0, b0, g0], args=(D, O, M, ST, Y), method="L-BFGS-B",
                             bounds=[(0, 1), (0, 1e4), (-30, 30)])
                if best is None or r.fun < best.fun:
                    best = r
    return dict(alpha=float(best.x[0]), beta=float(best.x[1]), gamma=float(best.x[2]), n=len(Y))


def analyze(run_dir):
    agents = json.load(open(os.path.join(run_dir, "agents_init.json"), encoding="utf-8"))
    nb = None
    per_agent = {}
    for f in glob.glob(os.path.join(run_dir, "trajectories", "R*.json")):
        h = sorted(json.load(open(f, encoding="utf-8"))["migration_history"], key=lambda r: r["step"])
        per_agent[os.path.basename(f)[:-5]] = h
        nb = nb or len(h[0]["context"]["options_considered"])
    n = len(agents)
    cap = round(2 * n / nb)
    final = [0] * nb
    for aid, h in per_agent.items():
        final[int(h[-1]["to_block"])] += 1
    groups = {"all": None}
    for key in ("model", "persona_label"):
        labels = {a.get(key) for a in agents}
        if len(labels) > 1:
            for lab in labels:
                groups[f"{key}={lab}"] = {a["agent_id"] for a in agents if a.get(key) == lab}
    acc = {g: {k: [0, 0.0, 0] for k in CATS} for g in groups}
    first = {g: [] for g in groups}
    for aid, h in per_agent.items():
        mine = [g for g, ids in groups.items() if ids is None or aid in ids]
        for r in h:
            pops = [int(r["context"]["options_considered"][str(b)]["population"]) for b in range(nb)]
            cur, to = int(r["from_block"]), int(r["to_block"])
            opt = options(pops, cur, cap)
            strict = {b: v for b, v in enumerate(opt) if b != cur and not v[2] and abs(v[0]) > EPS and abs(v[1]) > EPS}
            if to == cur or to in strict:
                for k, pred in CATS.items():
                    ks = [b for b, v in strict.items() if pred(v[0], v[1])]
                    if ks:
                        for g in mine:
                            acc[g][k][0] += to in ks
                            acc[g][k][1] += len(ks) / (len(strict) + 1)
                            acc[g][k][2] += 1
            if int(r["step"]) == 0:
                mask = [b == cur or not opt[b][2] for b in range(nb)]
                if mask[to]:
                    d_ind = [v[0] for v in opt]
                    d_oth = [v[1] - v[0] for v in opt]
                    conflict = any(mask[b] and b != cur and d_ind[b] * d_oth[b] < -EPS for b in range(nb))
                    rec = (d_ind, [v[1] for v in opt], mask, [b == cur for b in range(nb)], to, conflict)
                    for g in mine:
                        first[g].append(rec)
    poa = welfare(final, cap) / n
    out = dict(N=n, blocks=nb, cap=cap, final=final, poa=poa, R=(poa - S_REF) / (1 - S_REF),
               gini=sum(abs(a - b) for a in final for b in final) / (2 * nb * n), groups={})
    for g in groups:
        out["groups"][g] = dict(bias={k: (100 * (o - e) / m if m else None) for k, (o, e, m) in acc[g].items()},
                                opp={k: m for k, (o, e, m) in acc[g].items()}, fit=fit_alpha(first[g]))
    return out


def job(d):
    try:
        st = json.load(open(os.path.join(d, "simulation_state.json")))
        if st.get("n_failed_decisions"):
            return None
        r = analyze(d)
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {str(e)[:80]}", dir=d)
    seed, model, name = d.split(os.sep)[-3:]
    r.update(source=d.split(os.sep)[-4], model=model, seed=seed, name=name)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dirs = []
    for pat in ("group/seed*/*/no_bbs_var0.7_*", "small/seed*/*/no_bbs_var0.7_none_B*", "cuc_check/seed*/*/no_bbs_var0.7_none*"):
        dirs += [d for d in sorted(glob.glob(os.path.join(RES, pat)))
                 if os.path.exists(os.path.join(d, "simulation_state.json")) and os.path.isdir(os.path.join(d, "trajectories"))]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for r in ex.map(job, dirs, chunksize=4) if r]
    bad = [r for r in rows if "error" in r]
    for r in bad[:10]:
        print("error", r["dir"], r["error"])
    rows = [r for r in rows if "error" not in r]
    json.dump(rows, open(os.path.join(RES, f"paper_metrics_{a.host}.json"), "w"))
    print(len(rows), "runs,", len(bad), "errors")


if __name__ == "__main__":
    main()
