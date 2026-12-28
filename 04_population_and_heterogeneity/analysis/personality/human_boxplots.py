"""Create the human boxplot summaries for Figs. S12 and S13 from an authorized CSV.

To recompute, run python human_boxplots.py INPUT.csv --out summary.json
Only the two group sizes and five boxplot statistics for each trait are exported.
"""
import argparse
import csv
import json
from math import isfinite
from pathlib import Path

from matplotlib.cbook import boxplot_stats

TRAITS = ["Neuroticism", "Conscientiousness", "Agreeableness", "Openness", "Extraversion"]
GROUPS = {"Human: no board": 99, "Human: board": 98}
KEYS = ("whislo", "q1", "med", "q3", "whishi")
SUMMARY = Path(__file__).with_suffix(".json")


def summarize(path):
    """Use the original quartiles and 1.5-IQR whiskers, omitting points and outliers."""
    data = {group: {trait: [] for trait in TRAITS} for group in GROUPS}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            group = row["group"]
            if group not in data:
                raise ValueError("Unexpected questionnaire group.")
            for trait in TRAITS:
                value = float(row[trait])
                if not 1 <= value <= 6:
                    raise ValueError("Expected score between 1 and 6.")
                data[group][trait].append(value)
    result = {}
    for group, n in GROUPS.items():
        boxes = {}
        for trait, scores in data[group].items():
            if len(scores) != n:
                raise ValueError(f"Expected {n} complete questionnaires for {group}.")
            stats = boxplot_stats(scores, whis=1.5)[0]
            boxes[trait] = {key: float(stats[key]) for key in KEYS}
        result[group] = {"n": n, "boxes": boxes}
    return result


def load_summary(path=SUMMARY):
    with path.open(encoding="utf-8") as file:
        summary = json.load(file)
    if set(summary) != set(GROUPS):
        raise ValueError("Expected one group per communication condition.")
    for group, n in GROUPS.items():
        stats = summary[group]
        if stats["n"] != n or set(stats["boxes"]) != set(TRAITS):
            raise ValueError("Unexpected group size or traits.")
        for box in stats["boxes"].values():
            values = [box[key] for key in KEYS]
            if (set(box) != set(KEYS) or values != sorted(values)
                    or any(not isfinite(x) or not 1 <= x <= 6 for x in values)):
                raise ValueError("Invalid boxplot summary.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Authorized questionnaire CSV with group and five trait columns.")
    parser.add_argument("--out", type=Path, required=True, help="New JSON file to create.")
    args = parser.parse_args()
    result = summarize(args.input)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
