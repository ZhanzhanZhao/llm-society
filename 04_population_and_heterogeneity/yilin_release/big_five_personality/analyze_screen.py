"""Screen summary: costly-altruism and selfish-gain excess choice (pp over uniform) per model x persona."""
import json
import os
import sys

from build_states import EPS, scenarios

ROOT = os.path.dirname(os.path.abspath(__file__))
STATES = {s["state_id"]: s for s in json.load(open(os.path.join(ROOT, "static_states.json"), encoding="utf-8"))}


def uniform(state, kind):
    sc = scenarios(state["pops"], state["cur"])
    strict = [v for b, v in sc.items() if b != state["cur"] and not v["full"]
              and abs(v["d_self"]) > EPS and abs(v["d_collective"]) > EPS]
    if kind == "A":
        k = sum(v["d_self"] < -EPS and v["d_collective"] > EPS for v in strict)
    else:
        k = sum(v["d_self"] > EPS and v["d_collective"] < -EPS for v in strict)
    return k / (len(strict) + 1)


def summarize(model, tag="_screen"):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", f"static_{model}{tag}.jsonl"), encoding="utf-8")]
    by = {}
    for r in rows:
        by.setdefault(r["cond"], []).append(r)
    out = {}
    for cond, rs in by.items():
        a = [r for r in rs if r["dilemma"] == "A"]
        s = [r for r in rs if r["dilemma"] == "S"]
        alt = sum(r["category"] == "altruistic" for r in a) / len(a)
        ego = sum(r["category"] == "egoistic" for r in s) / len(s)
        alt_x = 100 * (alt - sum(uniform(STATES[r["state_id"]], "A") for r in a) / len(a))
        ego_x = 100 * (ego - sum(uniform(STATES[r["state_id"]], "S") for r in s) / len(s))
        out[cond] = dict(alt=alt, ego=ego, alt_x=alt_x, ego_x=ego_x,
                         stay=sum(r["category"] == "stay" for r in rs) / len(rs),
                         bad=sum(r["category"] in ("parse_fail", "invalid", "invalid_full") for r in rs))
    return out


def main(models):
    order = ["none", "scr_mid", "scr_A5", "scr_A6", "scr_O5", "scr_O6", "scr_OA5", "scr_OA6", "scr_OAC5", "scr_OAC6",
             "scr_AC6", "scr_OA6_Elow", "scr_OA6_Nlow"]
    lines = []
    for m in models:
        res = summarize(m)
        lines += [f"\n## {m}\n", "| persona | costly altruism rate (A states) | excess pp | selfish gain rate (S states) | "
                  "excess pp | stay | invalid |", "|---|---|---|---|---|---|---|"]
        for c in order:
            if c in res:
                r = res[c]
                lines.append(f"| {c} | {r['alt']:.0%} | {r['alt_x']:+.1f} | {r['ego']:.0%} | {r['ego_x']:+.1f} | "
                             f"{r['stay']:.0%} | {r['bad']} |")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(ROOT, "results", "screen_summary.md"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen3-32b", "o3-mini", "gpt-5.6-luna"])
