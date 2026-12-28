"""Empty-block analysis of the no-persona size runs: when does a block become empty, by which kind of move,
and is it ever filled again.

Reads step_log.json (decisions in order, with block densities before and after each decision) of every no-persona
run under results/group, results/small and results/cuc_check. Maps whose block capacity is 2 are skipped (no costly
option exists there). Writes one row per run to results/trap_runs_<host>.json.
Usage: python analyze_trap.py <host tag>
"""
import glob
import json
import os
import re
import socket
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
EPS = 1e-9


def u(rho):
    return 2 * rho if rho <= 0.5 else 1.5 - rho


def kind(ds, dc):
    if ds > EPS and dc > EPS:
        return "win_win"
    if ds < -EPS and dc > EPS:
        return "altruistic"
    if ds > EPS and dc < -EPS:
        return "egoistic"
    if ds < -EPS and dc < -EPS:
        return "lose_lose"
    return "neutral"


def analyze(run_dir):
    steps = json.load(open(os.path.join(run_dir, "step_log.json"), encoding="utf-8"))
    n = len(json.load(open(os.path.join(run_dir, "agents_init.json"), encoding="utf-8")))
    first = steps[0]["actions"][0]["density_before"]
    nb = len(first)
    cap = round(2 * n / nb)
    pops = [round(d * cap) for d in first]
    init_empty = sum(p == 0 for p in pops)
    events, open_empty, refills, entries_into_empty = [], {b for b in range(nb) if pops[b] == 0}, 0, []
    t, fill, fill_costly, drain, drain_gain = 0, 0, 0, 0, 0
    for st in steps:
        for a in st["actions"]:
            before = [round(d * cap) for d in a["density_before"]]
            after = [round(d * cap) for d in a["density_after"]]
            if before != after:
                src = next(b for b in range(nb) if after[b] == before[b] - 1)
                dst = next(b for b in range(nb) if after[b] == before[b] + 1)
                ds = u(after[dst] / cap) - u(before[src] / cap)
                dc = sum(x * u(x / cap) for x in after) - sum(x * u(x / cap) for x in before)
                if 2 * before[dst] < cap:
                    fill += 1
                    fill_costly += ds < -EPS
                if 2 * before[src] <= cap and 2 * before[dst] >= cap:
                    drain += 1
                    drain_gain += ds > EPS
                if after[src] == 0:
                    events.append(dict(step=st["step"], t=t, block=src, kind=kind(ds, dc), d_self=round(ds, 4), d_sys=round(dc, 4)))
                    open_empty.add(src)
                if before[dst] == 0:
                    entries_into_empty.append(dict(step=st["step"], kind=kind(ds, dc), d_self=round(ds, 4), d_sys=round(dc, 4)))
                    if dst in open_empty:
                        refills += 1
                        open_empty.discard(dst)
            t += 1
    final = pops if not steps else [round(d * cap) for d in steps[-1]["actions"][-1]["density_after"]]
    poa = sum(x * u(x / cap) for x in final) / n
    return dict(N=n, blocks=nb, cap=cap, init_empty=init_empty, emptied=len(events), first_empty_step=events[0]["step"] if events else None,
                empty_kinds=[e["kind"] for e in events], refilled=refills, entries=len(entries_into_empty),
                entry_kinds=[e["kind"] for e in entries_into_empty], final_empty=sum(x == 0 for x in final), poa=poa, optimal=poa > 0.999,
                decisions=t, fill=fill, fill_costly=fill_costly, drain=drain, drain_gain=drain_gain,
                empty_ds=[e["d_self"] for e in events])


def main():
    host = sys.argv[1] if len(sys.argv) > 1 else socket.gethostname()
    rows = []
    pats = [("group", os.path.join(RES, "group", "seed*", "*", "no_bbs_var0.7_none*")),
            ("small", os.path.join(RES, "small", "seed*", "*", "no_bbs_var0.7_none_B*")),
            ("cuc", os.path.join(RES, "cuc_check", "seed*", "*", "no_bbs_var0.7_none*"))]
    for src, pat in pats:
        for d in sorted(glob.glob(pat)):
            if not os.path.exists(os.path.join(d, "simulation_state.json")) or not os.path.exists(os.path.join(d, "step_log.json")):
                continue
            seed, model, name = d.split(os.sep)[-3:]
            if model.startswith("mix__") or re.search(r"B\dH2$", name):
                continue
            try:
                if json.load(open(os.path.join(d, "simulation_state.json"))).get("n_failed_decisions"):
                    continue
                r = analyze(d)
            except Exception as e:
                print("skip", d, type(e).__name__, str(e)[:80])
                continue
            r.update(source=src, model=model, seed=seed, name=name)
            rows.append(r)
    out = os.path.join(RES, f"trap_runs_{host}.json")
    json.dump(rows, open(out, "w"), indent=0)
    print(len(rows), "runs ->", out)


if __name__ == "__main__":
    main()
