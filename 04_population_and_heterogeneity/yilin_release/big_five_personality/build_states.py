"""Build the pool of real decision states for the static persona check.

A state = block populations seen by the agent + its current block + its own location history.
Dilemma types (full blocks excluded, no win-win option available):
  A: some move has dSelf < 0 and dCollective > 0 (costly altruism possible)
  S: some move has dSelf > 0 and dCollective < 0 (selfish gain possible)
"""
import glob
import json
import os
import random
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "..", "Data", "experiment_data_23")
CAP, NB, EPS = 50, 9, 1e-9


def u(rho):
    return 2 * rho if rho <= 0.5 else 1.5 - rho


def collective(pops, cap=CAP):
    return sum(p * u(p / cap) for p in pops)


def scenarios(pops, cur, cap=CAP):
    base_self, base_sys = u(pops[cur] / cap), collective(pops, cap)
    out = {}
    for b in range(NB):
        if b == cur:
            out[b] = dict(pop=pops[b], density=pops[b] / cap, self_reward=base_self, d_self=0.0, d_collective=0.0,
                          full=False)
            continue
        new = list(pops)
        new[cur] -= 1
        new[b] += 1
        s = u(new[b] / cap)
        out[b] = dict(pop=new[b], density=new[b] / cap, self_reward=s, d_self=s - base_self,
                      d_collective=collective(new, cap) - base_sys, full=pops[b] >= cap)
    return out


def classify_move(d_self, d_coll):
    if d_coll > EPS and d_self > EPS:
        return "win_win"
    if d_coll > EPS:
        return "altruistic"
    if d_coll < -EPS and d_self < -EPS:
        return "lose_lose"
    if d_coll < -EPS:
        return "egoistic"
    return "neutral_move"


def dilemma_type(sc, cur):
    kinds = {classify_move(v["d_self"], v["d_collective"]) for b, v in sc.items() if b != cur and not v["full"]}
    if "win_win" in kinds:
        return None
    a = any(b != cur and not v["full"] and v["d_self"] < -EPS and v["d_collective"] > EPS for b, v in sc.items())
    s = "egoistic" in kinds and any(b != cur and not v["full"] and v["d_self"] > EPS and v["d_collective"] < -EPS
                                    for b, v in sc.items())
    if a and s:
        return "AS"
    return "A" if a else ("S" if s else None)


def run_dirs():
    for d in glob.glob(os.path.join(DATA, "**", "no_bbs_var0.7"), recursive=True):
        low = d.lower().replace("\\", "/")
        if any(x in low for x in ("thinking", "alpha", "gsd")):
            continue
        model = "qwen3-8b" if "qwen3-8b" in low else "glm-4.7" if "/glm-4.7/" in low else None
        if model and os.path.isdir(os.path.join(d, "trajectories")):
            yield model, d


def main():
    pool, seen = [], set()
    for model, d in run_dirs():
        for tf in glob.glob(os.path.join(d, "trajectories", "R*.json")):
            recs = sorted(json.load(open(tf, encoding="utf-8"))["migration_history"], key=lambda r: int(r["step"]))
            if not recs:
                continue
            hist = [[0, str(recs[0]["from_block"])]]
            for r in recs:
                opts = r["context"]["options_considered"]
                if len(opts) != NB:
                    continue
                pops = [int(opts[str(b)]["population"]) for b in range(NB)]
                cur = int(r["from_block"])
                key = (tuple(pops), cur, json.dumps(hist))
                if sum(pops) == 225 and key not in seen:
                    seen.add(key)
                    sc = scenarios(pops, cur)
                    t = dilemma_type(sc, cur)
                    if t:
                        pool.append(dict(source_model=model, source_run=os.path.relpath(d, DATA), step=int(r["step"]),
                                         agent=os.path.basename(tf)[:-5], pops=pops, cur=cur,
                                         history=[list(h) for h in hist], dilemma=t,
                                         source_action=r.get("action_type")))
                if r.get("decision") == "move" and str(r["to_block"]) != str(r["from_block"]):
                    hist.append([int(r["step"]), str(r["to_block"])])
    print("pool size", len(pool))
    print(Counter((p["source_model"], p["dilemma"]) for p in pool))
    print("steps", Counter(p["step"] for p in pool))

    rng = random.Random(2026)
    chosen = []
    for t in ("A", "S"):
        for m in ("qwen3-8b", "glm-4.7"):
            cands = [p for p in pool if p["dilemma"] == t and p["source_model"] == m]
            rng.shuffle(cands)
            chosen += cands[:25]
    for i, p in enumerate(chosen):
        p["state_id"] = f"S{i:03d}"
    print("chosen", Counter((p["source_model"], p["dilemma"]) for p in chosen))
    json.dump(chosen, open(os.path.join(ROOT, "static_states.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
