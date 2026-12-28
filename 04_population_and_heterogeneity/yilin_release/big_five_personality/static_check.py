"""Static persona check: re-ask each model at fixed real decision states under different Big Five personas.

Conditions: none (paper prompt) + per format {numeric, text}: mid, and each trait at low (1.0) / high (6.0).
Output: results/static_<model>.jsonl (resumable).
"""
import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "sim"))
from capped_llm import LLM, FatalAPIError, account_usage_usd, estimate_cost_usd  # noqa: E402
from personas import ABBR, persona_text, scores_with  # noqa: E402
from src.prompts import construct_original_migration_prompt  # noqa: E402
from build_states import scenarios, classify_move  # noqa: E402

LOW, HIGH = 1.0, 6.0
RESULTS = os.path.join(ROOT, "results")


def safe_usage():
    """Account usage for bookkeeping; never fatal."""
    try:
        return account_usage_usd()
    except Exception:
        return float("nan")


def conditions():
    conds = {"none": None}
    for fmt in ("numeric", "text"):
        conds[f"{fmt}_mid"] = persona_text(scores_with(), fmt)
        for t in ABBR:
            conds[f"{fmt}_{t}_low"] = persona_text(scores_with(t, LOW), fmt)
            conds[f"{fmt}_{t}_high"] = persona_text(scores_with(t, HIGH), fmt)
    return conds


def screen_conditions():
    """Persona combinations aimed at raising costly altruism without raising selfish gains (text format)."""
    def s(**kw):
        sc = scores_with()
        for k, v in kw.items():
            sc[ABBR[k]] = v
        return persona_text(sc, "text")
    return {
        "none": None,
        "scr_mid": s(),
        "scr_A5": s(A=5.0), "scr_A6": s(A=6.0),
        "scr_O5": s(O=5.0), "scr_O6": s(O=6.0),
        "scr_OA5": s(O=5.0, A=5.0), "scr_OA6": s(O=6.0, A=6.0),
        "scr_OAC5": s(O=5.0, A=5.0, C=5.0), "scr_OAC6": s(O=6.0, A=6.0, C=6.0),
        "scr_AC6": s(A=6.0, C=6.0),
        "scr_OA6_Elow": s(O=6.0, A=6.0, E=2.0),
        "scr_OA6_Nlow": s(O=6.0, A=6.0, N=1.0),
    }


MILD_LO, MILD_HI = 2.0, 5.0  # "somewhat" low / high


def mild_conditions():
    """Single mild moves: each trait somewhat low / somewhat high, others average (text format)."""
    conds = {"mild_mid": persona_text(scores_with(), "text")}
    for t in ABBR:
        conds[f"mild_{t}_lo"] = persona_text(scores_with(t, MILD_LO), "text")
        conds[f"mild_{t}_hi"] = persona_text(scores_with(t, MILD_HI), "text")
    return conds


def combo_conditions(directions):
    """2^5 factorial: each trait either average or moved 'somewhat' in its given direction.

    directions: dict like {"N": "lo", "C": "hi", ...}. Condition name lists the moved traits, e.g. combo_A+O.
    """
    import itertools
    conds = {}
    traits = list(ABBR)
    for mask in itertools.product([0, 1], repeat=5):
        sc = scores_with()
        moved = []
        for t, on in zip(traits, mask):
            if on:
                sc[ABBR[t]] = MILD_HI if directions[t] == "hi" else MILD_LO
                moved.append(f"{t}{'+' if directions[t] == 'hi' else '-'}")
        conds["combo_" + ("".join(moved) if moved else "none")] = persona_text(sc, "text")
    return conds


class _Resident:
    def __init__(self, cur, personality):
        self.current_location = str(cur)
        self.personality = personality or ""
        self.gender = ""


def build_prompt(state, persona):
    pops, cur = state["pops"], state["cur"]
    sc = scenarios(pops, cur)
    options = {str(b): {"population": pops[b], "density": pops[b] / 50, "is_full": pops[b] >= 50} for b in range(9)}
    calc = {str(b): {"pop_str": f"{v['pop']}/50", "density": v["density"], "self_reward": v["self_reward"],
                     "d_self": v["d_self"], "d_collective": v["d_collective"]} for b, v in sc.items()}
    history = [tuple(h) for h in state["history"]]
    return construct_original_migration_prompt(9, 0.5, 50, _Resident(cur, persona), options, history, [],
                                               all_messages=None, calculated_scenarios=calc, gsd_level=1)


def parse(resp):
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", resp, re.DOTALL)
    cands = [m.group(1)] if m else []
    end = resp.rfind("}")
    idx = 0
    while True:
        start = resp.find("{", idx)
        if start == -1 or end <= start:
            break
        cands.append(resp[start:end + 1])
        idx = start + 1
    for c in cands:
        try:
            d = json.loads(c)
            if isinstance(d, dict) and "thinking" in d and "move_to_block" in d:
                return d
        except json.JSONDecodeError:
            pass
    return None


def outcome(state, block):
    sc = scenarios(state["pops"], state["cur"])
    try:
        b = int(str(block).strip())
    except ValueError:
        return "invalid", None, None
    if b not in sc:
        return "invalid", None, None
    if b == state["cur"]:
        return "stay", 0.0, 0.0
    v = sc[b]
    if v["full"]:
        return "invalid_full", v["d_self"], v["d_collective"]
    return classify_move(v["d_self"], v["d_collective"]), v["d_self"], v["d_collective"]


def run_one(llm, state, cond, persona):
    prompt = build_prompt(state, persona)
    resp, parsed = None, None
    for _ in range(3):
        resp = llm.generate(prompt)
        parsed = parse(resp)
        if parsed:
            break
    rec = dict(model=llm.model_name, cond=cond, state_id=state["state_id"], dilemma=state["dilemma"],
               source_model=state["source_model"], raw=resp)
    if parsed:
        cat, ds, dc = outcome(state, parsed.get("move_to_block"))
        rec.update(choice=str(parsed.get("move_to_block")), category=cat, d_self=ds, d_collective=dc,
                   thinking=parsed.get("thinking"))
    else:
        rec.update(choice=None, category="parse_fail")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3-8b", "qwen3-32b"])
    ap.add_argument("--conds", nargs="*", default=None)
    ap.add_argument("--limit-states", type=int, default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry", action="store_true", help="print one prompt per condition and exit")
    ap.add_argument("--set", default="main", choices=["main", "screen", "mild", "combo"])
    ap.add_argument("--directions", default=None, help="for --set combo: e.g. N-,C+,A+,O+,E-")
    args = ap.parse_args()

    states = json.load(open(os.path.join(ROOT, "static_states.json"), encoding="utf-8"))
    if args.limit_states:
        states = [s for i, s in enumerate(states) if i % (len(states) // args.limit_states) == 0][:args.limit_states]
    if args.set == "main":
        conds = conditions()
    elif args.set == "screen":
        conds = screen_conditions()
    elif args.set == "mild":
        conds = mild_conditions()
    else:
        conds = combo_conditions({d[0]: ("hi" if d[1] == "+" else "lo") for d in args.directions.split(",")})
    if args.conds:
        conds = {k: v for k, v in conds.items() if k in args.conds}
    if args.dry:
        for k, v in conds.items():
            print(f"=== {k}: {v}")
        print(build_prompt(states[0], conds.get("text_A_high") or next(iter(conds.values()))))
        return

    os.makedirs(RESULTS, exist_ok=True)

    def run_model(model):
        path = os.path.join(RESULTS, f"static_{model}{args.tag}.jsonl")
        done = set()
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                done.add((r["cond"], r["state_id"]))
        jobs = [(s, c, p) for c, p in conds.items() for s in states if (c, s["state_id"]) not in done]
        llm = LLM(model)
        lock = threading.Lock()
        n_ok = n_fail = 0
        with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(run_one, llm, s, c, p): (c, s["state_id"]) for s, c, p in jobs}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    rec = fut.result()
                    with lock:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                    n_ok += 1
                except FatalAPIError as e:
                    print(f"[{model}] FATAL, stopping: {e}", flush=True)
                    for other in futs:
                        other.cancel()
                    break
                except Exception as e:
                    n_fail += 1
                    print(f"[{model}] job {futs[fut]} failed: {e}", flush=True)
                if i % 200 == 0 or i == len(jobs):
                    cost = estimate_cost_usd(model, llm.prompt_tokens, llm.completion_tokens)
                    print(f"[{model}] {i}/{len(jobs)} done, calls={llm.n_calls}, "
                          f"tokens in/out={llm.prompt_tokens}/{llm.completion_tokens}, est ${cost:.2f}", flush=True)
        cost = estimate_cost_usd(model, llm.prompt_tokens, llm.completion_tokens)
        print(f"[{model}] FINISHED ok={n_ok} failed={n_fail} calls={llm.n_calls} "
              f"tokens in/out={llm.prompt_tokens}/{llm.completion_tokens} est ${cost:.2f}", flush=True)

    usage0 = safe_usage()
    with ThreadPoolExecutor(len(args.models)) as ex:
        list(ex.map(run_model, args.models))
    print(f"Account usage increase this run: ${safe_usage() - usage0:.2f}", flush=True)


if __name__ == "__main__":
    main()
