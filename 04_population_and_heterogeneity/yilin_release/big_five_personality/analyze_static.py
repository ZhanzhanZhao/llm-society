"""Summarize the static persona check.

For each model x condition: altruistic-choice rate on A-dilemma states and egoistic-choice rate on S-dilemma states.
Trait effects: high minus low (same states, paired bootstrap 95% CI), per format.
"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAITS = ["N", "C", "A", "O", "E"]
NAMES = dict(N="Neuroticism", C="Conscientiousness", A="Agreeableness", O="Openness", E="Extraversion")


def load(model, tag=""):
    rows = {}
    for line in open(os.path.join(ROOT, "results", f"static_{model}{tag}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        rows[(r["cond"], r["state_id"])] = r
    return rows


def indicator(r):
    if r["dilemma"] == "A":
        return 1.0 if r["category"] == "altruistic" else 0.0
    return 1.0 if r["category"] == "egoistic" else 0.0


def rate(rows, cond, dilemma):
    xs = [indicator(r) for (c, _), r in rows.items() if c == cond and r["dilemma"] == dilemma]
    return (sum(xs) / len(xs) if xs else float("nan")), len(xs)


def paired_diff(rows, c_hi, c_lo, dilemma, n_boot=2000, seed=0):
    sids = sorted({s for (c, s), r in rows.items() if r["dilemma"] == dilemma})
    pairs = [(indicator(rows[(c_hi, s)]), indicator(rows[(c_lo, s)])) for s in sids
             if (c_hi, s) in rows and (c_lo, s) in rows]
    d = [a - b for a, b in pairs]
    est = sum(d) / len(d)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n_boot))
    return est, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)], len(d)


def main(models, tag=""):
    out = []
    for model in models:
        rows = load(model, tag)
        conds = sorted({c for c, _ in rows}, key=lambda c: (c != "none", c))
        out.append(f"\n## {model}\n")
        out.append("| condition | altruistic rate (A states) | egoistic rate (S states) | stay | parse fail / invalid |")
        out.append("|---|---|---|---|---|")
        for c in conds:
            ra, na = rate(rows, c, "A")
            rs, ns = rate(rows, c, "S")
            rs_c = [r for (cc, _), r in rows.items() if cc == c]
            stay = sum(r["category"] == "stay" for r in rs_c) / len(rs_c)
            bad = sum(r["category"] in ("parse_fail", "invalid", "invalid_full") for r in rs_c)
            out.append(f"| {c} | {ra:.0%} (n={na}) | {rs:.0%} (n={ns}) | {stay:.0%} | {bad} |")
        out.append("\nTrait effects, high minus low, percentage points [95% CI]:\n")
        out.append("| trait | format | altruistic (A states) | egoistic (S states) |")
        out.append("|---|---|---|---|")
        for t in TRAITS:
            for fmt in ("numeric", "text"):
                hi, lo = f"{fmt}_{t}_high", f"{fmt}_{t}_low"
                if (hi, "S000") not in rows and not any(c == hi for c, _ in rows):
                    continue
                a = paired_diff(rows, hi, lo, "A")
                s = paired_diff(rows, hi, lo, "S")
                out.append(f"| {NAMES[t]} | {fmt} | {100*a[0]:+.0f} [{100*a[1]:+.0f}, {100*a[2]:+.0f}] "
                           f"| {100*s[0]:+.0f} [{100*s[1]:+.0f}, {100*s[2]:+.0f}] |")
    text = "\n".join(out)
    print(text)
    with open(os.path.join(ROOT, "results", f"static_summary{tag}.md"), "w", encoding="utf-8") as f:
        f.write("# Static persona check summary\n" + text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen3-8b", "qwen3-32b"])
