"""Count occupancy transitions from the main experiment's per-resident histories.

Each transition is scored using its own recorded pre-move population vector.
These event totals do not require imposing a turn order on resident histories.
"""
import csv
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from zipfile import ZipFile

from raw_metrics import RunMeasures, _utility_numerators, _sacrifice_choice, recovery_from_occupancies

HERE = Path(__file__).resolve().parent
MAIN_LOGS = HERE.parents[2] / "01_main_experiment/data/runs.zip"
FIGURE_RUNS = HERE.parent / "figure3_current/figure3_runs.csv"


def replay_main(archive, paths, row):
    rid = row["run_id"]
    utility = _utility_numerators(50)
    total = [k * v for k, v in enumerate(utility)]
    counters = Counter()
    initial, final, last = Counter(), Counter(), Counter()
    endpoint = json.loads(archive.read(rid + "/simulation_state.json")).get("convergence_step")
    expected = 0.0
    if len(paths) != 225:
        raise ValueError(f"Expected 225 histories for {rid}")
    for path in paths:
        history = sorted(json.loads(archive.read(path))["migration_history"], key=lambda x: x["step"])
        origin = int(history[0]["from_block"])
        initial[origin] += 1
        location = origin
        for action in history:
            a, b = int(action["from_block"]), int(action["to_block"])
            c = action["context"]
            state = c.get("true_block_state") or c["options_considered"]
            counts = [int(state[str(j)]["population"]) for j in range(9)]
            if origin != a or counts[a] <= 0 or sum(counts) != 225:
                raise ValueError(f"Inconsistent resident history: {path}")
            origin = b
            if endpoint is None or endpoint < 0 or action["step"] <= endpoint:
                location = b
            opportunity = _sacrifice_choice(counts, a, b, 50, utility, total)
            if opportunity is not None:
                choice, chance = opportunity
                counters["opportunities"] += 1
                counters["chosen"] += choice
                expected += chance
            if a == b:
                continue
            src, dst = counts[a], counts[b]
            counters["costly_entries"] += dst < 25 and utility[dst + 1] < utility[src]
            counters["refilled"] += dst == 0
            counters["empty_events"] += src == 1
            counters["to_one"] += src == 2
            counters["regained"] += dst == 1
            if src == 1:
                own = utility[dst+1] - utility[src]
                collective = total[dst+1] - total[dst] - total[src]
                counters["win_win_departures"] += own > 0 and collective > 0
        final[location] += 1
        last[origin] += 1
    last_blocks = tuple(last[j] for j in range(9))
    blocks = tuple(final[j] for j in range(9))
    # All blocks start above one, and none is refilled at this size. Therefore
    # every exit from one resident (to zero or two) follows a two-to-one event.
    if (min(initial[j] for j in range(9)) < 2 or counters["refilled"] or
            counters["empty_events"] != last_blocks.count(0) or counters["to_one"] !=
            counters["empty_events"] + counters["regained"] + last_blocks.count(1)):
        raise ValueError(f"Cannot use the recorded event totals for {rid}")
    opp = counters["opportunities"]
    R = recovery_from_occupancies(blocks, 50, 225)
    bias = 100 * (counters["chosen"] - expected) / opp
    if (list(blocks) != json.loads(row["final_blocks"]) or opp != int(row["opportunities"]) or
            not isclose(R, float(row["recovery_R"]), abs_tol=1e-9, rel_tol=0) or
            not isclose(bias, float(row["sacrifice_bias_pp"]), abs_tol=1e-9, rel_tol=0)):
        raise ValueError(f"Main trajectory disagrees with Figure 3 for {rid}")
    report = RunMeasures(R, bias, opp, 0, counters["empty_events"], counters["costly_entries"], blocks)
    events = Counter(emptied=counters["empty_events"], regained=counters["regained"],
                     still_one=last_blocks.count(1), win_win_departures=counters["win_win_departures"])
    return report, events


def main_runs():
    with FIGURE_RUNS.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["population"] == "225"]
    keys = {(r["model"], int(r["seed"])) for r in rows}
    if len(rows) != 50 or len(keys) != 50 or any(s not in range(42, 47) for _, s in keys):
        raise ValueError("Expected the five main-experiment runs for every model.")
    with ZipFile(MAIN_LOGS) as archive:
        histories = defaultdict(list)
        for path in archive.namelist():
            if "/trajectories/R" in path and path.endswith(".json"):
                histories[path.split("/trajectories/")[0]].append(path)
        for row in rows:
            result, episodes = replay_main(archive, histories[row["run_id"]], row)
            yield row, result, episodes
