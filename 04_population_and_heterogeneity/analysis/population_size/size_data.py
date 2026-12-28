"""Data behind the nine-block population-size comparison.

Replay the smaller cities from the two size archives and the 225-resident cities
from the main experiment without a message board, run labels 42 through 46.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

from raw_metrics import RunMeasures, replay_run
from main_replay import FIGURE_RUNS, MAIN_LOGS, main_runs


ARCHIVE = (Path(__file__).resolve().parents[2] / "raw_runs" /
           "size_and_personality_runs.zip")
ADDITIONAL_LOGS = ARCHIVE.with_name("city_size_additional_logs.zip")
RESULTS = "LLM_Society_Data_Code/big_five_personality/results/"
CONDITIONS = {"none_B9H4": 18, "none_H10": 45, "none_H22": 99}
POPULATIONS = (*CONDITIONS.values(), 225)
POSITIVE = ("qwen3-8b", "gemini-2.5-pro", "deepseek-reasoner")
NEGATIVE = ("gpt-5.6-terra", "glm-4.7", "claude-opus-4-6", "o3-mini",
            "qwen3-32b", "gpt-5.6-luna", "claude-sonnet-4-6")


@dataclass(frozen=True)
class Estimate:
    mean: float
    sd: float
    model_means: dict[str, float]


@dataclass(frozen=True)
class GroupResult:
    recovery: Estimate
    sacrifice_bias: Estimate  # percentage points above uniform choice
    sacrifice_bias_by_run: dict[str, tuple[float, ...]]  # eligible runs, by model


@dataclass(frozen=True)
class SizeResult:
    positive: GroupResult
    negative: GroupResult
    refilled: int
    empty_events: int
    run_count: int
    runs_with_logs: int
    first_return_delta_total: float
    first_return_delta_own: float


def read_cohort(archive, stem):
    """Use the paper's ten models, preferring macbook for duplicate run identifiers."""
    runs = {}
    for host in ("mini", "macbook"):
        member = f"{RESULTS}{stem}_{host}.json"
        for row in json.loads(archive.read(member)):
            condition = row["name"].replace("no_bbs_var0.7_", "", 1)
            population = CONDITIONS.get(condition)
            model = row["model"]
            if model.lower().startswith("qwen3-8b"):
                model = "qwen3-8b"
            if population is None or model not in POSITIVE + NEGATIVE:
                continue
            if model == "qwen3-8b" and population >= 45 and row["source"] not in ("cuc", "cuc_check"):
                continue
            runs[population, model, row["seed"]] = (row, member)
    return runs


def _agree(a, b):
    if a is None or b is None:
        return a is b
    return isclose(a, b, rel_tol=0, abs_tol=1e-9)


def _checked_run(archive, additional_logs, key, row, events):
    population, _, _ = key
    if row["N"] != population or events["N"] != population or events["blocks"] != 9:
        raise ValueError(f"Inconsistent city dimensions: {key}")
    relative = f"{row['source']}/{row['seed']}/{row['model']}/{row['name']}"
    original_dir = RESULTS + relative
    extra_dir = "results/" + relative
    if original_dir + "/step_log.json" in archive.NameToInfo:
        source, run_path = archive, original_dir
        if extra_dir + "/step_log.json" in additional_logs.NameToInfo:
            for filename in ("step_log.json", "simulation_state.json"):
                if archive.read(f"{original_dir}/{filename}") != additional_logs.read(f"{extra_dir}/{filename}"):
                    raise ValueError(f"Conflicting copies of {filename}: {key}")
    else:
        source, run_path = additional_logs, extra_dir
    result = replay_run(source, run_path, population)
    group = row["groups"]["all"]
    if (not _agree(result.recovery, row["R"])
            or not _agree(result.sacrifice_bias, group["bias"]["altruistic"])
            or result.opportunities != group["opp"]["altruistic"]
            or result.refilled != events["refilled"] or result.empty_events != events["emptied"]
            or result.costly_entries != events["fill_costly"] or result.final != tuple(row["final"])):
        raise ValueError(f"Run reconstruction disagrees with archived analysis: {key}")
    return result, Path(source.filename).name, f"{run_path}/step_log.json"


def _group_estimate(model_means):
    """Equal weight per model, with between-model sample SD."""
    values = model_means.values()
    return Estimate(mean(values), stdev(values), model_means)


def _group_metrics(population, models, cells):
    recovery = {}
    sacrifice = {}
    sacrifice_runs = {}
    for model in models:
        runs = cells[population, model]
        recovery[model] = mean(r.recovery for r in runs)
        sacrifice_runs[model] = tuple(r.sacrifice_bias for r in runs if r.sacrifice_bias is not None)
        sacrifice[model] = mean(sacrifice_runs[model])
    return GroupResult(_group_estimate(recovery), _group_estimate(sacrifice), sacrifice_runs)


def _first_return(population):
    """Move one resident from the fullest of eight balanced blocks to block nine."""
    capacity = 2 * population // 9
    origin = (population + 7) // 8

    def utility(residents):
        density = residents / capacity
        return min(2 * density, 1.5 - density)

    before = origin * utility(origin)
    after = (origin - 1) * utility(origin - 1) + utility(1)
    return after - before, utility(1) - utility(origin)


def load_size_data(archive_path=ARCHIVE, audit_path=None, *, additional_logs_path=ADDITIONAL_LOGS,
                   populations=POPULATIONS):
    """Build panels from individual runs. Optionally write one provenance row per run."""
    cells = defaultdict(list)
    audit = []
    with ZipFile(archive_path) as archive, ZipFile(additional_logs_path) as additional_logs:
        metrics = read_cohort(archive, "paper_metrics")
        vacancies = read_cohort(archive, "trap_runs")
        if metrics.keys() != vacancies.keys():
            raise ValueError("The choice and vacancy records describe different runs")
        for key, (row, metric_member) in sorted(metrics.items()):
            population, model, seed = key
            if population not in populations:
                continue
            events, event_member = vacancies[key]
            run, log_archive, log = _checked_run(archive, additional_logs, key, row, events)
            cells[population, model].append(run)
            audit.append((population, model, seed, "decision_log",
                          run.recovery, run.sacrifice_bias, run.opportunities, run.refilled,
                          run.empty_events, log_archive, log, metric_member, event_member,
                          run.costly_entries))

    if 225 in populations:
        for row, run, episodes in main_runs():
            model = row["model"]
            cells[225, model].append(run)
            audit.append((225, model, "seed" + row["seed"], "resident_histories",
                          run.recovery, run.sacrifice_bias, run.opportunities, run.refilled,
                          run.empty_events, MAIN_LOGS.name, row["run_id"] + "/trajectories/",
                          row["source_record"], "", run.costly_entries))

    results = summarize(cells, populations)
    if audit_path is not None:
        with open(audit_path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("population", "model", "seed", "source", "recovery",
                             "sacrifice_bias_pp", "eligible_decisions", "refilled",
                             "empty_events", "decision_log_archive", "decision_log_member",
                             "choice_record_member", "vacancy_record_member", "costly_entries"))
            writer.writerows(audit)
    return results

def summarize(cells, populations):
    results = {}
    for population in populations:
        for model in POSITIVE + NEGATIVE:
            expected = 20 if population == 18 else (10 if model == "qwen3-8b" and population in (45, 99) else 5)
            if len(cells[population, model]) != expected:
                raise ValueError(f"Expected {expected} runs for {model} at N={population}")
        runs = [r for model in POSITIVE + NEGATIVE for r in cells[population, model]]
        total, own = _first_return(population)
        results[population] = SizeResult(
            positive=_group_metrics(population, POSITIVE, cells),
            negative=_group_metrics(population, NEGATIVE, cells),
            refilled=sum(r.refilled for r in runs),
            empty_events=sum(r.empty_events for r in runs),
            run_count=len(runs), runs_with_logs=len(runs),
            first_return_delta_total=total, first_return_delta_own=own,
        )

    return results


def load_compact(populations=POPULATIONS):
    """Recreate S8 and S9 without the large raw archives after a verified replay."""
    cells = defaultdict(list)
    seen = set()
    with Path(__file__).with_name("figure2_run_sources.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            n, model, seed = int(row["population"]), row["model"], row["seed"]
            key = n, model, seed
            if key in seen or n not in POPULATIONS or model not in POSITIVE + NEGATIVE:
                raise ValueError(f"Unexpected run: {key}")
            if n == 225 and (seed not in {f"seed{i}" for i in range(42, 47)}
                             or row["decision_log_archive"] != MAIN_LOGS.name):
                raise ValueError(f"Wrong main cohort: {key}")
            seen.add(key)
            opportunity = int(row["eligible_decisions"])
            bias = float(row["sacrifice_bias_pp"]) if opportunity else None
            cells[n, model].append(RunMeasures(
                float(row["recovery"]), bias, opportunity, int(row["refilled"]),
                int(row["empty_events"]), int(row["costly_entries"]), ()))
    return summarize(cells, populations)


def rebuild_tables(out):
    """Persist the S9 replay and the S8 subset using exactly the Figure 3 labels."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "figure2_run_sources.csv"
    data = load_size_data(audit_path=path)
    for n, result in data.items():
        print(n, result.run_count, "runs,", result.refilled, "refilled of", result.empty_events)
    with path.open(newline="") as source:
        index = {(r["model"], int(r["population"]), int(r["seed"][4:])): r
                 for r in csv.DictReader(source)}
    with FIGURE_RUNS.open(newline="") as source:
        selected = list(csv.DictReader(source))
    with FIGURE_RUNS.with_name("figure3_panels_AB.csv").open(newline="") as source:
        labels = {r["model"]: r["model_label"] for r in csv.DictReader(source)}
    records = []
    for r in selected:
        model, n, seed = r["model"], int(r["population"]), int(r["seed"])
        if n == 9:
            continue
        raw = index[model, n, seed]
        if not (_agree(float(raw["sacrifice_bias_pp"]), float(r["sacrifice_bias_pp"]))
                and _agree(float(raw["recovery"]), float(r["recovery_R"]))):
            raise ValueError(f"Raw replay differs from Figure 3 at {model}, {n}, {seed}")
        records.append((labels[model], n, seed, raw["sacrifice_bias_pp"]))
    if len(index) != 360 or len(records) != 200:
        raise ValueError("Incomplete cohort")
    with (out / "model_sacrifice_bias_boxplots_five_runs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("model", "population", "seed", "sacrifice_bias_pp"))
        writer.writerows(records)


if __name__ == "__main__":
    rebuild_tables(Path(__file__).resolve().parent)
