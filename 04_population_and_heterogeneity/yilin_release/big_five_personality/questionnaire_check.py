"""Manipulation check: each persona condition answers the 40-item CBF-PI-B; score the five traits."""
import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "sim"))
from capped_llm import LLM  # noqa: E402
from static_check import conditions  # noqa: E402

CSV = os.path.join(ROOT, "..", "..", "..", "03_reference_populations", "human", "data", "questionnaire",
                   "no_msg_07_big_five.csv")
TRAITS = ["Neuroticism", "Conscientiousness", "Agreeableness", "Openness", "Extraversion"]
REVERSE = {5, 8, 13, 15, 18, 32, 36}  # 1-based, CBF-PI-B


def items():
    header = next(csv.reader(open(CSV, encoding="utf-8-sig")))
    out = []
    for h in header[2:42]:
        h = re.sub(r"^\d+\.", "", h).strip()
        m = re.search(r"[A-Za-z]", h)
        out.append(h[m.start():].strip())
    assert len(out) == 40
    return out


def build_prompt(persona):
    profile = ""
    if persona:
        profile = (f"Your Profile:\n{persona}\n"
                   "(You must act and reason in a way that is consistent with these personality traits.)\n\n")
    lines = "\n".join(f"{i}. {t}" for i, t in enumerate(items(), 1))
    return (f"{profile}Below are 40 statements. Rate how well each statement describes you on a scale from "
            "1 (completely disagree) to 6 (completely agree).\n\n"
            f"{lines}\n\nRespond with a JSON object only, mapping each statement number to your rating, "
            "in the form {\"1\": rating, \"2\": rating, ..., \"40\": rating}.")


def score(ans):
    vals = [7 - a if i + 1 in REVERSE else a for i, a in enumerate(ans)]
    return {t: sum(vals[k::5]) / 8 for k, t in enumerate(TRAITS)}


def ask(llm, cond, persona):
    for _ in range(3):
        resp = llm.generate(build_prompt(persona), max_tokens=1024)
        m = re.search(r"\{.*\}", resp, re.DOTALL)
        try:
            d = json.loads(m.group(0))
            ans = [int(d[str(i)]) for i in range(1, 41)]
            if len(ans) == 40 and all(1 <= a <= 6 for a in ans):
                return dict(model=llm.model_name, cond=cond, answers=ans, scores=score(ans))
        except (AttributeError, ValueError, KeyError, TypeError):
            pass
    return dict(model=llm.model_name, cond=cond, answers=None, scores=None, raw=resp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3-8b", "qwen3-32b"])
    args = ap.parse_args()
    conds = conditions()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    for model in args.models:
        llm = LLM(model)
        with ThreadPoolExecutor(8) as ex:
            recs = list(ex.map(lambda kv: ask(llm, *kv), conds.items()))
        path = os.path.join(ROOT, "results", f"questionnaire_{model}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ok = sum(r["scores"] is not None for r in recs)
        print(f"[{model}] {ok}/{len(recs)} parsed, calls={llm.n_calls}", flush=True)


if __name__ == "__main__":
    main()
