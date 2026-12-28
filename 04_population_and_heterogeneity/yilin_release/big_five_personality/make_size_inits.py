"""Initial maps for the society-size experiment: same var0.7 density pattern, different block capacity H.

N = 9 * H * 0.5. Block populations are the H=50 densities scaled to H (largest-remainder rounding, no empty block).
"""
import json
import os
import random

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(ROOT, "sim", "agent_initialization", "citizens_var0.7.json")


def scaled_pops(H, base_pops, base_H=50):
    n = int(round(9 * H * 0.5))
    raw = [p / base_H * H for p in base_pops]
    pops = [max(1, int(x)) for x in raw]
    order = sorted(range(9), key=lambda i: raw[i] - int(raw[i]), reverse=True)
    i = 0
    while sum(pops) < n:
        pops[order[i % 9]] += 1
        i += 1
    while sum(pops) > n:
        j = max(range(9), key=lambda k: pops[k] - raw[k])
        pops[j] -= 1
    return pops


def main():
    base = json.load(open(BASE, encoding="utf-8"))
    base_pops = [sum(str(d["residence"]) == str(b) for d in base) for b in range(9)]
    print("H=50 base:", base_pops)
    for H in (10, 22, 100):
        pops = scaled_pops(H, base_pops)
        agents = [{"residence": str(b)} for b, p in enumerate(pops) for _ in range(p)]
        random.Random(H).shuffle(agents)
        path = os.path.join(ROOT, "sim", "agent_initialization", f"citizens_var0.7_H{H}.json")
        json.dump(agents, open(path, "w", encoding="utf-8"))
        dens = [round(p / H, 2) for p in pops]
        print(f"H={H}: N={sum(pops)} pops={pops} densities={dens}")
    print("H=50 densities:", [round(p / 50, 2) for p in base_pops])


if __name__ == "__main__":
    main()
