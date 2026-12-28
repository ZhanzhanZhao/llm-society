"""Audit stated-intent labels and compare strict and replenishment-inclusive choice bias.

Run with Python 3 from any directory. Output includes pooled action counts and
equally weighted model means, using the 200 runs in the main GSD 1 comparison.
"""
import os
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from conditional_probability import CAPACITY, STRICT_CATEGORIES, categories


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STRICT = "Altruistic Sacrifice"
LOSS = "Lose-Lose"


def audit_run(run):
    folder = Path(os.environ['LLM_SOCIETY_REPLAY']) / run['source']
    judge_file = folder / "impact_analysis.json"
    labels = json.loads(judge_file.read_bytes()) if judge_file.is_file() else []
    positive = {(r["agent_id"], r["step"], r["thinking"]) for r in labels}
    assert len(positive) == len(labels)
    histories = sorted((folder / "trajectories").glob("R*.json"))
    assert len(histories) == 225
    counts = Counter()
    counts["audited_runs"] = int(judge_file.is_file())
    for history in histories:
        for record in json.loads(history.read_bytes())["migration_history"]:
            menu = categories(record)
            target = str(record["to_block"]) if record["decision"] == "move" else None
            if target is not None:
                assert menu[target] == record["action_type"]
                if menu[target] not in STRICT_CATEGORIES:
                    continue
            menu = {k: v for k, v in menu.items() if v in STRICT_CATEGORIES}
            counts["retained"] += 1
            context = record["context"]
            blocks = context.get("true_block_state") or context["options_considered"]
            population = {str(k): int(v["population"]) for k, v in blocks.items()}
            origin = str(record["from_block"])
            strict = {k for k, v in menu.items() if v == STRICT}
            replenishing_losses = {k for k, v in menu.items() if v == LOSS
                                   and population[k] < min(population[origin], CAPACITY / 2)}
            for name, options in (("strict", strict), ("broader", strict | replenishing_losses)):
                if options:
                    counts[name + "_opportunities"] += 1
                    counts[name + "_selected"] += int(target in options)
                    counts[name + "_expected"] += len(options) / (len(menu) + 1)
            if menu.get(target) == LOSS:
                counts["losses"] += 1
                counts["unaudited_losses"] += int(not judge_file.is_file())
                counts["losses_with_strict_option"] += int(bool(strict))
                key = (history.stem, record["step"], record["thinking"])
                if key in positive:
                    counts["labeled_positive"] += 1
                    positive.remove(key)
    assert not positive, f"Unmatched archived labels in {folder}"
    baseline = run["categories"]["altruistic"]
    assert counts["retained"] == run["behavioral_decisions"]
    assert counts["losses"] == run["categories"]["lose_lose"]["selected"]
    assert counts["strict_selected"] == baseline["selected"]
    assert counts["strict_opportunities"] == baseline["opportunities"]
    assert abs(counts["strict_expected"] - baseline["uniform_baseline_sum"]) < 1e-7
    return counts


def main():
    runs = json.loads((HERE.parent / "results/excess_choice_results.json").read_bytes())["runs"]
    assert len(runs) == 200
    pooled = defaultdict(Counter)
    by_model = defaultdict(Counter)
    biases = defaultdict(list)
    for run in runs:
        counts = audit_run(run)
        model, condition = run["model"], run["condition"]
        pooled[condition].update(counts)
        by_model[model, condition].update(counts)
        for name in ("strict", "broader"):
            bias = 100 * (counts[name + "_selected"] - counts[name + "_expected"]) / counts[name + "_opportunities"]
            biases[model, condition, name].append(bias)
    fields = ("retained", "strict_selected", "losses", "audited_runs",
              "labeled_positive", "unaudited_losses", "losses_with_strict_option", "broader_selected")
    print("condition", *fields, sep="\t")
    for condition, counts in pooled.items():
        print(condition, *(counts[k] for k in fields), sep="\t")
    print("model\tcondition\tstrict_selected\tlosses\tlabeled_positive\tunaudited_losses")
    for (model, condition), counts in sorted(by_model.items()):
        if counts["losses"]:
            print(model, condition, counts["strict_selected"], counts["losses"],
                  counts["labeled_positive"], counts["unaudited_losses"], sep="\t")
    print("model\tno-board strict\tno-board broader\tboard strict\tboard broader")
    for model in sorted({r["model"] for r in runs}):
        values = [biases[model, c, n] for c in ("Absent", "Present") for n in ("strict", "broader")]
        assert all(len(v) == 10 for v in values)
        print(model, *(f"{mean(v):+.2f}" for v in values), sep="\t")


if __name__ == "__main__":
    main()
