"""Reproduce the occupancy-episode and Gemini comparisons in the city-size results."""

import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path
from zipfile import ZipFile

from size_data import ADDITIONAL_LOGS, ARCHIVE, NEGATIVE
from main_replay import main_runs


EPISODE_POPULATIONS = (45, 99, 225)
FITTED_RULE_POPULATIONS = (99, 225)


def one_resident_outcomes(rounds, population):
    """Count the next occupancy change of a block after a departure from two to one."""
    initial = rounds[0]["actions"][0]["density_before"]
    capacity = 2 * population // len(initial)
    occupancy = [round(d * capacity) for d in initial]
    pending = set()
    outcomes = Counter()
    for step in rounds:
        for action in step["actions"]:
            after = [round(d * capacity) for d in action["density_after"]]
            for block, (previous, current) in enumerate(zip(occupancy, after)):
                if previous == current:
                    continue
                if block in pending:
                    if previous != 1 or current not in (0, 2):
                        raise ValueError(f"Invalid occupancy transition: {previous} to {current}")
                    outcomes["emptied" if current == 0 else "regained"] += 1
                    pending.remove(block)
                if previous == 2 and current == 1:
                    pending.add(block)
            occupancy = after
    outcomes["still_one"] = len(pending)
    return outcomes


def report_episodes(rows, archives):
    counts = {n: Counter() for n in EPISODE_POPULATIONS}
    histories = {(r["model"], "seed" + r["seed"]): e for r, _, e in main_runs()}
    win_wins = sum(e["win_win_departures"] for (m, _), e in histories.items() if m in NEGATIVE)
    print(f"Win–win departures emptying a block, seven-model group, N=225: {win_wins}")
    gemini_declines = 0
    for row in rows:
        n = int(row["population"])
        if n not in counts:
            continue
        if n == 225:
            events = histories[row["model"], row["seed"]]
            outcomes = Counter({key: events[key] for key in ("emptied", "regained", "still_one")})
        else:
            archive = archives[row["decision_log_archive"]]
            rounds = json.loads(archive.read(row["decision_log_member"]))
            outcomes = one_resident_outcomes(rounds, n)
        counts[n].update(outcomes)
        counts[n]["logs"] += 1
        if n in FITTED_RULE_POPULATIONS and row["model"] == "gemini-2.5-pro":
            gemini_declines += sum(outcomes.values())

    print("Residents   Logs   Episodes   Emptied   Regained two   Still one at run end")
    for n, c in [*counts.items(), ("All", sum(counts.values(), Counter()))]:
        episodes = c["emptied"] + c["regained"] + c["still_one"]
        print(f"{n:>9} {c['logs']:>6} {episodes:>10} {c['emptied']:>9}"
              f" {c['regained']:>14} {c['still_one']:>22}")
    suboptimal = [r for r in rows if int(r["population"]) in counts
                  and not isclose(float(r["recovery"]), 1.0, abs_tol=1e-12)]
    vacancies = sum(int(r["empty_events"]) > int(r["refilled"]) for r in suboptimal)
    print(f"Suboptimal runs ending with an empty block: {vacancies}/{len(suboptimal)}")
    print(f"Gemini at {FITTED_RULE_POPULATIONS} residents: {gemini_declines} declines from two to one.")


def report_gemini(rows):
    sizes = FITTED_RULE_POPULATIONS
    observed = [row for row in rows
                if int(row["population"]) in sizes and row["model"] == "gemini-2.5-pro"]
    fitted = json.loads(Path(__file__).with_name("fitted_rules_225.json").read_bytes())["gemini-2.5-pro"]["cells"]
    runs = len(observed)
    optimal = sum(isclose(float(row["recovery"]), 1.0, rel_tol=0, abs_tol=1e-12) for row in observed)
    emptied = sum(int(row["empty_events"]) > 0 for row in observed)
    costly_moves = sum(int(row["costly_entries"]) for row in observed)
    print(f"Gemini at {sizes} residents: {optimal}/{runs} optimal,"
          f" {emptied}/{runs} ever had an empty block,"
          f" {costly_moves} personally costly moves into below-half-full blocks.")

    cells = [fitted[str(n)] for n in sizes]
    simulations = sum(c["reps"] for c in cells)
    optimal = sum(round(c["reps"] * c["opt"]) for c in cells)
    end_empty = sum(round(c["reps"] * c["empty"]) for c in cells)
    print(f"Fitted rule at the same sizes: {optimal}/{simulations} optimal,"
          f" {end_empty}/{simulations} ended with an empty block.")


if __name__ == "__main__":
    with Path(__file__).with_name("figure2_run_sources.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with ZipFile(ARCHIVE) as original, ZipFile(ADDITIONAL_LOGS) as additional:
        report_episodes(rows, {ARCHIVE.name: original, ADDITIONAL_LOGS.name: additional})
        report_gemini(rows)
