"""Reproduce Supplementary Table S9, the four-model check and the block 8 analysis.

Python 3.9+, standard library. Run without arguments to check the committed files.
Use --archive PATH to rebuild the compact turn records from data-v1/replay_inputs.zip.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "01_main_experiment" / "code"))
from conditional_probability import STRICT_CATEGORIES, categories, utility
from welfare_recovery import recovery

PROMPTS = {"original": "standard", "paraphrase": "rephrased", "reordered": "reordered"}
VISIBILITY = ["all", "neighborhood", "own"]
QWEN = "Qwen3-8B"
DISPLAY = [(QWEN, p) for p in PROMPTS] + [("o3-mini", "original")]
TURN_FILE = "turns.csv.gz"
POP = [f"n{i}" for i in range(9)]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def extract(path, runs):
    """Export only block counts and executed choices in the recorded order."""
    digest = json.loads((ROOT / "DATASETS.json").read_bytes())["replay_inputs.zip"]["sha256"]
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Unexpected replay archive")
    turns = []
    with ZipFile(path) as bundle:
        name, = [p for p in bundle.namelist() if p.endswith("/02_data/experiment_manifest.json")]
        prefix = name.split("02_data/")[0]
        sources = {r["run_id"]: r for r in json.loads(bundle.read(name))["runs"]}
        for key, run in runs.items():
            source = sources[key]
            if run["raw_status"] == "summary_and_initial_only":
                summary = source["metrics"]
                check(summary["ec"]["altruistic"] == run["choice_counts"]["altruistic"]
                      and math.isclose(recovery(summary["eta"]), run["R"])
                      and summary["decisions"] == run["decisions"], key)
                continue
            data = bundle.read(prefix + source["replay_archive"])
            with ZipFile(io.BytesIO(data)) as archive:
                history = {f"R{i}": json.loads(archive.read(f"trajectories/R{i}.json"))["migration_history"]
                           for i in range(225)}
                for step in json.loads(archive.read("step_log.json")):
                    check(len(step["actions"]) == 225, key)
                    for j, action in enumerate(step["actions"], 1):
                        choice = history[action["resident_id"]][step["step"]]
                        state = choice["context"]["true_block_state"]
                        turns.append(dict(run_id=key, turn=225*step["step"] + j,
                                          origin=int(choice["from_block"]),
                                          destination=int(choice["to_block"]),
                                          **{p: int(state[str(i)]["population"]) for i, p in enumerate(POP)}))
    return encode(turns)


def replay(run, turns):
    """Use objective menus, including hidden options, and executed destinations."""
    selected = eligible = 0
    expected = 0.0
    only8 = Counter()
    first_empty = None
    endpoint = None
    previous = None
    for turn, row in enumerate(turns, 1):
        origin, dest = row["origin"], row["destination"]
        pop = [int(row[p]) for p in POP]
        check(int(row["turn"]) == turn and (previous is None or pop == previous),
              f"Turn order or city state differs at {run['run_id']} turn {turn}")
        state = {str(i): {"population": n} for i, n in enumerate(pop)}
        menu = categories({"from_block": origin, "context": {"options_considered": state}})
        # This turn changes the opportunity set for the following resident.
        pop[int(origin)] -= 1
        pop[int(dest)] += 1
        previous = pop
        if pop[8] == 0 and first_empty is None:
            first_empty = turn
        if turn == 225 * run["endpoint_round"]:
            endpoint = pop.copy()
        # A blocked attempt has the same origin and executed destination.
        if dest != origin and menu[dest] not in STRICT_CATEGORIES:
            continue
        sacrifices = [k for k, v in menu.items() if v == "Altruistic Sacrifice"]
        if sacrifices:
            eligible += 1
            selected += dest in sacrifices
            expected += len(sacrifices) / (1 + sum(v in STRICT_CATEGORIES for v in menu.values()))
            if sacrifices == ["8"]:
                action = "stay" if dest == origin else "enter" if dest == "8" else "other"
                only8[action] += 1
    check(len(turns) == run["decisions"] and endpoint == run["endpoint_population"]
          and previous == run["final_population"], run["run_id"])
    R = recovery(sum(n * utility(n) for n in endpoint) / 225)
    details = dict(sole_block8=sum(only8.values()), stays=only8["stay"], entries=only8["enter"],
                   other_moves=only8["other"], first_empty_turn=first_empty, final_block8=previous[8])
    return selected, eligible, expected, R, details


def calculate(run, turns):
    counts = run["choice_counts"]["altruistic"]
    if run["raw_status"] == "summary_and_initial_only":
        check(not turns and run["model"] == QWEN and run["prompt"] == "original"
              and run["visibility"] == "all", run["run_id"])
        selected, eligible = counts["selected"], counts["opportunities"]
        expected, R = counts["uniform_baseline_sum"], run["R"]
        details = {}
    else:
        selected, eligible, expected, R, details = replay(run, turns)
    observed, baseline = 100 * selected / eligible, 100 * expected / eligible
    bias = observed - baseline
    check(selected == counts["selected"] and eligible == counts["opportunities"]
          and math.isclose(expected, counts["uniform_baseline_sum"], abs_tol=1e-8)
          and math.isclose(R, run["R"], abs_tol=1e-8)
          and math.isclose(bias, run["bias_pp"]["altruistic"], abs_tol=1e-8), run["run_id"])
    return dict(run_id=run["run_id"], model=run["model"], prompt=PROMPTS[run["prompt"]],
                board="on" if run["board"] else "off", visibility=run["visibility"],
                seed=run["seed"], turns=run["decisions"], sacrifices=selected, eligible=eligible,
                observed_pct=f"{observed:.4f}", uniform_pct=f"{baseline:.4f}",
                R=f"{R:.3f}", bias_pp=f"{bias:+.1f}", source="replay" if details else "summary",
                capped=run["capped_without_stopping_criterion"]), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Re-extract the compact data from replay_inputs.zip")
    parser.add_argument("--out", type=Path, help="Write regenerated files here instead of checking them")
    args = parser.parse_args()
    records = json.loads((HERE.parent / "visibility_wording_measures.json").read_bytes())["runs"]
    runs = {r["run_id"]: r for r in records if r["protocol"] == "optional_board"}
    check(len(runs) == 36 and {r["seed"] for r in runs.values()} == {42}, "Unexpected sample")
    data = extract(args.archive, runs) if args.archive else gzip.decompress((HERE / TURN_FILE).read_bytes())
    turns = {key: [] for key in runs}
    for row in csv.DictReader(io.StringIO(data.decode())):
        turns[row["run_id"]].append(row)
    cells, detail = {}, {}
    for key, r in runs.items():
        cell = (r["model"], r["prompt"], r["board"], r["visibility"])
        cells[cell], detail[cell] = calculate(r, turns[key])
    check(len(cells) == len(runs), "Repeated conditions")
    # Keep the same runs in both panels. Additional standard-prompt models
    # enter the four-model comparison in the caption only.
    table = [cells[m, p, b, v] for m, p in DISPLAY for b in (False, True) for v in VISIBILITY]
    prompts = []
    for p in PROMPTS:
        k = (QWEN, p, False, "all")
        counts = detail[k]
        prompts.append(dict(cells[k], **{name: counts.get(name) for name in
                            ("sole_block8", "stays", "entries", "other_moves", "first_empty_turn", "final_block8")}))
    checks = []
    for m in sorted({r["model"] for r in runs.values()}):
        for b in (False, True):
            full = cells[m, "original", b, "all"]
            own = cells[m, "original", b, "own"]
            checks.append(dict(model=m, board=full["board"], R_full=full["R"], R_own=own["R"],
                               bias_full_pp=full["bias_pp"], bias_own_pp=own["bias_pp"]))
    for name, rows in [("table_s9.csv", table), ("qwen_full_no_board.csv", prompts),
                       ("standard_visibility.csv", checks)]:
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / name).write_bytes(encode(rows))
        else:
            check(encode(rows) == (HERE / name).read_bytes(), f"Reproduction differs in {name}")
    if args.out:
        (args.out / TURN_FILE).write_bytes(gzip.compress(data, mtime=0))
    elif args.archive:
        check(data == gzip.decompress((HERE / TURN_FILE).read_bytes()), "Turn records differ")
    print(f"Table S9: {len(table)} conditions, {len(prompts)} Qwen3-8B prompts, "
          f"{len(checks)} full-city vs. own-block comparisons.")


if __name__ == "__main__":
    main()
