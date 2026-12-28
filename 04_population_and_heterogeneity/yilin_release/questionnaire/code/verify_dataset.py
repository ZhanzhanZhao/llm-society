"""Read-only audit of the completed questionnaires; writes a separate report."""

import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/questionnaire_repeated"
RUNS = ["balanced40_20261115", "balanced40_teacher_supplement_20261115"]
KEY = ("model", "condition", "orderID")


def check(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def keyed(rows, columns):
    out = {tuple(r[c] for c in columns): r for r in rows}
    check(len(out) == len(rows), f"Duplicate keys in {columns}")
    return out


def same(actual, expected, label):
    check(math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12),
          f"Value differs: {label}")


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        check(key not in out, "Duplicate JSON answer key")
        out[key] = value
    return out


def parse_answers(content):
    try:
        return json.loads(content, object_pairs_hook=unique_object)
    except json.JSONDecodeError:
        import re
        blocks = re.findall(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", content, re.I)
        check(len(blocks) == 1, "Expected one complete JSON answer")
        return json.loads(blocks[0], object_pairs_hook=unique_object)


def describe(values):
    ordered = sorted(values)
    quartiles = statistics.quantiles(ordered, n=4, method="inclusive")
    return dict(n=len(values), mean=statistics.mean(values), sd=statistics.stdev(values),
                median=statistics.median(values), q1=quartiles[0], q3=quartiles[2],
                min=min(values), max=max(values))


def main():
    manifest_path = ROOT / "outputs/questionnaire_conditions.json"
    manifest = read_json(manifest_path)
    design = read_json(ROOT / "outputs/questionnaire_repeated_design.json")
    check(hashlib.sha256(manifest_path.read_bytes()).hexdigest() ==
          design["conditionManifestSHA256"], "Frozen manifest hash differs")
    traits, reverse = manifest["traits"], set(manifest["reverse_items"])
    check(reverse == {5, 8, 13, 15, 18, 32, 36}, "Reverse-key set differs")
    conditions = {c["id"]: c for c in manifest["conditions"]}
    orders = {o["orderID"]: o["originalItemOrder"] for o in design["orders"]}
    check(len(conditions) == 38 and len(orders) == 40, "Condition/order count differs")
    check(all(sorted(order) == list(range(1, 41)) for order in orders.values()), "Bad permutation")
    check(all(len({order[i] for order in orders.values()}) == 40 for i in range(40)),
          "Positions are not balanced")
    adjacent = Counter(pair for order in orders.values() for pair in zip(order, order[1:]))
    check(len(adjacent) == 1560 and set(adjacent.values()) == {1}, "Adjacency is not balanced")
    scores = keyed(read_csv("model_scores.csv"), KEY)
    items = keyed(read_csv("model_item_answers.csv"), KEY)
    expected = {(c["model"], c["condition"], order)
                for c, order in itertools.product(conditions.values(), orders)}
    check(set(scores) == set(items) == expected and len(expected) == 1520, "Coverage differs")

    def score(answers):
        corrected = [7 - v if i in reverse else v for i, v in enumerate(answers, 1)]
        return {trait: sum(corrected[k::5]) / 8 for k, trait in enumerate(traits)}

    accepted, attempts = {}, 0
    raw_hashes = {}
    for name in RUNS:
        path = ROOT / "outputs/questionnaire_runs" / name / "responses.jsonl"
        raw_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                attempts += 1
                if not record["valid"] or record["id"] in accepted:
                    continue
                task = tuple(record[k] for k in KEY)
                condition_id = f'{record["model"]}/{record["condition"]}'
                check(record["id"] == f'{condition_id}/{record["orderID"]}', "Task ID differs")
                order = orders[record["orderID"]]
                check(record["originalItemOrder"] == order, "Saved item order differs")
                original = "\n".join(f"{i}. {text}" for i, text in enumerate(manifest["items"], 1))
                reordered = "\n".join(f"{i}. {manifest['items'][v - 1]}" for i, v in enumerate(order, 1))
                prompt = conditions[condition_id]["prompt"].replace(original, reordered)
                check(record["request"]["messages"] == [{"role": "user", "content": prompt}],
                      "Questionnaire prompt differs")
                check(record["httpStatus"] == 200 and record["finishReason"] == "stop",
                      "Accepted response was not completed")
                if record["model"] == "glm-4.7" or record["model"].startswith("qwen3"):
                    check(not record["reasoningTokens"] and not record["reasoningChars"],
                          "Reasoning present in a disabled-thinking condition")
                payload = parse_answers(record["data"]["choices"][0]["message"]["content"])
                check(type(payload) is dict and set(payload) == {str(i) for i in range(1, 41)},
                      "Answer keys differ")
                check(all(type(v) is int and 1 <= v <= 6 for v in payload.values()), "Invalid answer")
                answers = [None] * 40
                for position, original_id in enumerate(order, 1):
                    answers[original_id - 1] = payload[str(position)]
                check(answers == record["parsed"]["answers"], "Saved answer mapping differs")
                check(answers == [int(items[task][f"item_{i}"]) for i in range(1, 41)],
                      "CSV item mapping differs")
                recomputed = score(answers)
                for trait in traits:
                    same(scores[task][trait], recomputed[trait], f"{task}/{trait}")
                    same(record["parsed"]["scores"][trait], recomputed[trait], "Raw score")
                accepted[record["id"]] = task
    check(set(accepted.values()) == expected and len(accepted) == 1520, "Raw coverage differs")

    humans = read_csv("human_scores_anonymized.csv")
    check(Counter(r["group"] for r in humans) == {"Human: no board": 99, "Human: board": 98},
          "Human group counts differ")
    keyed(humans, ("group", "within_group_row"))
    check(all(1 <= float(r[t]) <= 6 for r in humans for t in traits), "Human score out of range")
    check(set(humans[0]) == {"group", "within_group_row", *traits}, "Unexpected human columns")

    delta_key = ("model", "condition", "reference", "orderID")
    deltas = keyed(read_csv("paired_deltas.csv"), delta_key)
    expected_deltas = {}
    for model, condition, order_id in scores:
        if condition == "none":
            continue
        for reference in (["none"] if condition == "neutral" else ["none", "neutral"]):
            expected_deltas[(model, condition, reference, order_id)] = {
                t: float(scores[(model, condition, order_id)][t]) -
                float(scores[(model, reference, order_id)][t]) for t in traits}
    check(set(deltas) == set(expected_deltas) and len(deltas) == 1960, "Paired coverage differs")
    for key, values in expected_deltas.items():
        for trait in traits:
            same(deltas[key][trait], values[trait], f"Delta {key}/{trait}")

    distribution = {}
    for row in [*scores.values(), *humans]:
        population = row.get("model", row.get("group"))
        condition = row.get("condition", "observed")
        for trait in traits:
            distribution.setdefault((population, condition, trait), []).append(float(row[trait]))
    saved_summary = keyed(read_csv("distribution_summary.csv"), ("population", "condition", "trait"))
    check(set(saved_summary) == set(distribution), "Distribution summary coverage differs")
    for key, values in distribution.items():
        for name, value in describe(values).items():
            same(saved_summary[key][name], value, f"Distribution {key}/{name}")
    paired_groups = {}
    for key, row in expected_deltas.items():
        for trait in traits:
            paired_groups.setdefault((*key[:3], trait), []).append(row[trait])
    saved_pairs = keyed(read_csv("paired_delta_summary.csv"), ("model", "condition", "reference", "trait"))
    check(set(saved_pairs) == set(paired_groups), "Paired summary coverage differs")
    for key, values in paired_groups.items():
        for name, value in describe(values).items():
            same(saved_pairs[key][name], value, f"Paired summary {key}/{name}")

    games = read_json(ROOT.parent / "big_five_personality/results/paper_tables.json")["persona"]
    selected = keyed(read_csv("selected_profile_changes.csv"), ("model",))
    chosen = read_json(DATA / "game_selected_profiles.json")
    check(len(selected) == len(chosen) == 7 and set(chosen) == {key[0] for key in selected},
          "Selected-model coverage differs")
    for (model,), row in selected.items():
        cells = games[model]
        successful = [v for v in ["somewhat", "quite", "very"]
                      if cells[v]["optimal"] == cells[v]["runs"]]
        level = successful[0] if successful else "very"
        adjective = "curious" if model == "qwen3-32b" else "warm"
        check(row["profile"] == f"{level} {adjective}" and chosen[model]["condition"] == level,
              "Game-selected profile differs")
        check(int(row["pairedOrders"]) == 40, "Selected paired count differs")
        for field, source in [("gameOptimalRuns", "optimal"), ("gameTotalRuns", "runs")]:
            same(row[field], cells[level][source], field)
            same(chosen[model][field], cells[level][source], field)
        for trait in traits:
            same(row[f"delta_{trait}"], statistics.mean(paired_groups[(model, level, "none", trait)]),
                 f"Selected change {model}/{trait}")

    audit = read_json(DATA / "audit.json")
    check(audit["complete"] and audit["acceptedResponses"] == 1520 and not audit["missingResponses"],
          "Saved audit is incomplete")
    same(audit["attempts"], attempts, "Attempts")
    report = {
        "checkedAt": datetime.now().astimezone().isoformat(), "status": "passed",
        "models": len(manifest["models"]), "conditions": len(conditions), "ordersPerCondition": 40,
        "rawAttempts": attempts, "modelQuestionnaires": len(scores),
        "humanQuestionnaires": len(humans), "pairedRows": len(deltas),
        "distributionSummaryRows": len(saved_summary), "pairedSummaryRows": len(saved_pairs),
        "selectedProfiles": len(selected), "rawResponseSHA256": raw_hashes,
        "checks": ["Frozen condition hash", "Position and directed-adjacency balance",
                   "First-valid raw selection and complete coverage", "Exact request prompts and item mapping",
                   "All model item scores", "Human anonymous schema, ranges and counts",
                   "All paired differences", "All distribution and paired summaries",
                   "Profiles selected from existing game outcomes"],
        "scope": "Offline questionnaire audit only; human raw items and original game trajectories were not re-audited.",
        "paidRequests": 0,
    }
    out = ROOT / "outputs/project_inventory/verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
