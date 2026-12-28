"""Reconstruct Supplementary Table S1 from the two uneven-game questionnaire exports."""
import csv
import statistics
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "questionnaire"
TRAITS = ("Neuroticism", "Conscientiousness", "Agreeableness", "Openness", "Extraversion")
REVERSE = {5, 8, 13, 15, 18, 32, 36}


def scores(filename):
    values = [[] for _ in TRAITS]
    with (DATA / filename).open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file)
        next(rows)
        for row in rows:
            items = list(map(int, row[2:]))
            if len(items) != 40 or any(x < 1 or x > 6 for x in items):
                raise ValueError(f"Invalid questionnaire in {filename}")
            keyed = [7 - x if i in REVERSE else x for i, x in enumerate(items, 1)]
            for i, group in enumerate(values):
                group.append(statistics.mean(keyed[i::5]))
    return values


def quantile(values, fraction):
    position = (len(values) - 1) * fraction
    i = int(position)
    return values[i] + (position - i) * (values[min(i + 1, len(values) - 1)] - values[i])


if __name__ == "__main__":
    absent, present = scores("no_msg_07_big_five.csv"), scores("msg_07_big_five.csv")
    assert (len(absent[0]), len(present[0])) == (99, 98)
    print("Trait | no board mean (SD) | board mean (SD) | pooled median [Q1, Q3] | range")
    for name, a, b in zip(TRAITS, absent, present):
        pool = sorted(a + b)
        print(f"{name} | {statistics.mean(a):.3f} ({statistics.stdev(a):.3f}) | "
              f"{statistics.mean(b):.3f} ({statistics.stdev(b):.3f}) | "
              f"{statistics.median(pool):.3f} [{quantile(pool, .25):.3f}, {quantile(pool, .75):.3f}] | "
              f"{min(pool):.3f}–{max(pool):.3f}")
