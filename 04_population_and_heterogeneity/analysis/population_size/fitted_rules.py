"""Reproduce S10C using means of first-round fits for the main no-board runs."""
import csv
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "01_main_experiment/results/excess_choice_results.json"
INITIAL = HERE.parents[1] / "yilin_release/big_five_personality/sim/agent_initialization"


def parameters():
    fits = defaultdict(list)
    for r in json.loads(DATA.read_bytes())["runs"]:
        if r["condition"] != "Absent" or r["seed"] not in (42, 43, 44, 45, 46):
            continue
        fits[r["model_key"]].append(r["alpha_fit"])
    if len(fits) != 10 or any(len(v) != 5 for v in fits.values()):
        raise ValueError("Expected all 50 main no-board fitted choices")
    return {model: {k: mean(r[k] for r in rows) for k in ("alpha", "beta", "gamma_stay")}
            for model, rows in fits.items()}


def init(n):
    filename = "citizens_var0.7" + ("_H22" if n == 99 else "") + ".json"
    residents = json.loads((INITIAL / filename).read_bytes())
    result = np.bincount([int(a["residence"]) for a in residents], minlength=9)
    if sum(result) != n:
        raise ValueError("Unexpected initial population")
    return result


def simulate(n, alpha, beta, gamma_stay, reps=200, max_steps=12):
    """Vectorize Yilin's simulate_logit.run over seeds, preserving the RNG stream."""
    cap = 2*n//9
    pops = np.tile(init(n), (reps, 1))
    home = np.repeat(np.arange(9), pops[0])
    home = np.tile(home, (reps, 1))
    density = np.arange(-1, cap+2) / cap
    lookup = np.minimum(2*density, 1.5-density)
    generators = [np.random.default_rng(1000*s+7) for s in range(reps)]
    quiet = np.zeros(reps, dtype=int)
    for _ in range(max_steps):
        idx = np.flatnonzero(quiet < 3)
        if not len(idx):
            break
        perm = np.array([generators[i].permutation(n) for i in idx])
        draws = np.array([generators[i].random(n) for i in idx])
        active = pops[idx]
        it = np.arange(len(idx))
        stays = np.zeros(len(idx), dtype=int)
        for t in range(n):
            agent = perm[:,t]
            origin = home[idx,agent]
            k = active[it,origin]
            stay_u = lookup[k+1]
            arrival = lookup[active+2]
            own = arrival - stay_u[:,None]
            total = ((active+1)*arrival - active*lookup[active+1] +
                     ((k-1)*lookup[k])[:,None] - (k*stay_u)[:,None])
            scores = beta * ((1-alpha)*own + alpha*total)
            scores[active >= cap] = -np.inf
            scores[it,origin] = gamma_stay
            p = np.exp(scores-scores.max(axis=1,keepdims=True))
            cdf = np.cumsum(p/p.sum(axis=1,keepdims=True), axis=1)
            cdf /= cdf[:, -1:]
            target = np.sum(cdf <= draws[:, t, None], axis=1)
            stays += target == origin
            active[it,origin] -= 1
            active[it,target] += 1
            home[idx,agent] = target
        pops[idx] = active
        quiet[idx] = np.where(stays/n >= .9, quiet[idx] + 1, 0)
    welfare = (pops * lookup[pops+1]).sum(axis=1) / n
    empty = (pops == 0).any(axis=1)
    return dict(N=n, reps=reps, opt=float(np.mean(welfare > .999)), empty=float(np.mean(empty)),
                exact_opt=float(np.mean((pops == cap//2).all(axis=1))))


def run():
    results = {}
    for model, theta in parameters().items():
        cells = {str(n):simulate(n, **theta) for n in (99,225)}
        results[model] = dict(params=theta, cells=cells)
        print(model, [sum(round(c[k]*c["reps"]) for c in cells.values())
                     for k in ("opt", "empty", "exact_opt")], flush=True)
    return results


if __name__ == "__main__":
    data = run()
    (HERE / "fitted_rules_225.json").write_text(json.dumps(data, indent=2)+"\n")
