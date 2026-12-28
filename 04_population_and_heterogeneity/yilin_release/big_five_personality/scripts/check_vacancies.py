"""Check the vacancy counts quoted in the Results (population-size section) against the decision logs.

Usage: python3 -I check_vacancies.py LOG_ROOT   (LOG_ROOT holds results/small and results/group from the 11-22 archive)
Counts, for the seven models with negative baseline sacrifice bias, vacancy events (a block falling to zero) and how
many were later refilled, at N=18 and at N>=45, and the payoff changes of each emptying move at N=225.
"""
import glob
import json
import os
import sys

SELF = ["glm-4.7", "gpt-5.6-terra", "o3-mini", "qwen3-32b", "claude-opus-4-6", "claude-sonnet-4-6", "gpt-5.6-luna"]
COND = {18: ("small", "no_bbs_var0.7_none_B9H4", 4), 45: ("group", "no_bbs_var0.7_none_H10", 10),
        99: ("group", "no_bbs_var0.7_none_H22", 22), 225: ("group", "no_bbs_var0.7_none", 50),
        450: ("group", "no_bbs_var0.7_none_H100", 100)}


def u(rho):
    return 2 * rho if rho <= 0.5 else 1.5 - rho


def welfare(p, cap):
    return sum(x * u(x / cap) for x in p)


def block(s):
    return int(str(s).split()[0])


def run(path, cap):
    log = json.load(open(path))
    first = log[0]["actions"][0]["density_before"]
    pops = [round(d * cap) for d in first]
    events = []            # (block, refilled?)
    open_vac = {}
    empt = []
    for st in log:
        for a in st["actions"]:
            pops = [round(d * cap) for d in a["density_before"]]
            src, dst = block(a["from"]), block(a["move"])
            if src == dst:
                continue
            after = [round(d * cap) for d in a["density_after"]]
            if pops[src] > 0 and after[src] == 0:
                du = u(after[dst] / cap) - u(pops[src] / cap)
                dU = welfare(after, cap) - welfare(pops, cap)
                empt.append((du, dU))
                open_vac[src] = len(events)
                events.append([src, False])
            if pops[dst] == 0 and after[dst] > 0 and dst in open_vac:
                events[open_vac.pop(dst)][1] = True
    return events, empt


def main():
    root = sys.argv[1]
    for n, (src, name, cap) in COND.items():
        tot = ref = runs = 0
        empt = []
        for m in SELF:
            for p in sorted(glob.glob(os.path.join(root, "results", src, "seed*", m, name, "step_log.json"))):
                ev, em = run(p, cap)
                runs += 1
                tot += len(ev)
                ref += sum(e[1] for e in ev)
                empt += em
        both_pos = sum(1 for du, dU in empt if du > 1e-9 and dU > 1e-9)
        print(f"N={n}: runs {runs}, vacancies {tot}, refilled {ref}; emptying moves {len(empt)}, "
              f"with du>0 and dU>0: {both_pos}")


if __name__ == "__main__":
    main()
