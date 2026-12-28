"""Replay the 12 public-board interventions and reconstruct Table S14.

Run with Python 3.8+ using the standard library. The original compressed
archive and the Figure S6 endpoint table are resolved relative to this file.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import random
import re
import statistics
import tarfile

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[1] / "neuron_server/upstream_release/paper_neuron_experiments.tar.gz"
FIG = HERE.parent / "fig_s6_three_seeds"
SEEDS = (512, 42, 43)
# Manually read each first public post, and record the block preferred or
# chosen by the poster. The archived author action and post text are checked
# below. The two posts listing alternatives (seed 43) both conclude with 1.
FOCAL = {512: (1, 1, 1, 2), 42: (1, 1, 5, None), 43: (1, 1, 1, 4)}
START = [26, 18, 28, 39, 16, 16, 39, 30, 13]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def key(row):
    return int(row["seed"]), int(row["multiplier"])


def histories(refs):
    names = {r["tar_member"] + "/trajectories": key(r) for r in refs}
    data = {k: {} for k in names.values()}
    with tarfile.open(INPUT, "r|gz") as t:
        for entry in t:
            parent, _, name = entry.name.rpartition("/")
            if parent not in names or not re.fullmatch(r"R\d+\.json", name):
                continue
            hist = json.load(t.extractfile(entry))["migration_history"]
            rid = int(name[1:-5])
            group = data[names[parent]]
            assert rid not in group
            group[rid] = hist
    assert len(data) == 12 and all(set(h) == set(range(225)) for h in data.values())
    return data


def replay(h, ref):
    s, l = key(ref)
    target = FOCAL[s][l]
    (nr,) = {len(x) for x in h.values()}
    n = START.copy()
    where = [int(h[i][0]["from_block"]) for i in range(225)]
    rows = []
    post = None
    first_visible = None
    poster_choice = None
    for step in range(nr):
        order = list(range(225))
        random.Random(s + step).shuffle(order)
        for rid in order:
            d = h[rid][step]
            c = d["context"]
            old, new = int(d["from_block"]), int(d["to_block"])
            assert int(d["step"]) == step and old == where[rid]
            assert [int(c["options_considered"][str(i)]["population"]) for i in range(9)] == n
            board = [m["content"] for m in c["message_board_snapshot"]]
            if post is None and board:
                assert len(board) == 1 and rows and target is not None
                post = board[0]
                first_visible = len(rows) + 1
                poster_choice = rows[-1]["chosen_block"]
                assert target == poster_choice and re.search(
                    r"\bblock\s+(?:id\s+)?" + str(target) + r"\b", post, re.I
                )
            visible = post is not None and post in board
            pop = n[target] if target is not None else None
            exposed = visible and pop >= 25
            chosen = exposed and new == target
            rows.append(
                dict(
                    seed=s,
                    multiplier=l,
                    decision=len(rows) + 1,
                    resident="R" + str(rid),
                    origin=old,
                    chosen_block=new,
                    focal_block=target,
                    visible=int(visible),
                    population_before=pop,
                    exposed=int(exposed),
                    selected=int(chosen),
                    entered=int(chosen and old != new),
                    stayed=int(chosen and old == new),
                )
            )
            n[old] -= 1
            n[new] += 1
            where[rid] = new
    assert (target is None) == (post is None)
    assert len(rows) == int(ref["decision"]) and n == [int(ref["n_" + str(i)]) for i in range(9)]
    u = sum(k * (2 * k if k <= 25 else 75 - k) for k in n) / 50
    base = 225 / (1 + math.sqrt(1 / 3))
    r = (u - base) / (225 - base)
    g = sum(abs(a - b) for a in n for b in n) / (2 * 9 * 225)
    assert abs(r - float(ref["R"])) < 1e-12 and abs(g - float(ref["G_pop"])) < 1e-12
    message = dict(
        seed=s,
        multiplier=l,
        block=target,
        poster_chosen_block=poster_choice,
        first_visible_decision=first_visible,
        first_post=post,
    )
    return rows, message


def counts(rows, ref):
    s, l = key(ref)
    t = FOCAL[s][l]
    a, b, n, k = (
        sum(x[field] for x in rows) for field in ["entered", "stayed", "exposed", "selected"]
    )
    assert a + b == k <= n
    return dict(
        seed=s,
        multiplier=l,
        focal_block=t,
        decisions=len(rows),
        entered=a,
        stayed=b,
        selected=k,
        exposed=n,
        selection_pct=100 * k / n if n else None,
        exposures_at_half=sum(r["exposed"] and r["population_before"] == 25 for r in rows),
        exposures_at_capacity=sum(r["exposed"] and r["population_before"] == 50 for r in rows),
        final_R=ref["R"],
        final_G_pop=ref["G_pop"],
    )


def verify_prior(rows, path, seed):
    ref = {
        (int(float(r["alpha"])), int(r["decision_index"]) + 1): r
        for r in read(path)
        if r["scenario"] == "with_bbs_var0.7"
        and int(r["seed"]) == seed
        and float(r["alpha"]).is_integer()
    }
    for row in rows:
        if row["seed"] != seed:
            continue
        old = ref.pop((row["multiplier"], row["decision"]))
        assert old["agent_id"] == row["resident"]
        for x, y in [
            ("current_block", "origin"),
            ("chosen_block", "chosen_block"),
            ("stale_exposed", "exposed"),
            ("stale_followed_decision", "selected"),
        ]:
            assert int(old[x]) == row[y], (seed, row["multiplier"], row["decision"], x)
    assert not ref


def main(out, prior42=None):
    out.mkdir(exist_ok=True, parents=True)
    refs = {key(x): x for x in read(FIG / "run_endpoints.csv")}
    histories_all = histories(refs.values())
    notes, all_rows, summary, first = [], [], [], []
    for s in SEEDS:
        for l in range(4):
            ref = refs[s, l]
            rows, note = replay(histories_all[s, l], ref)
            notes.append(note)
            all_rows.extend(rows)
            summary.append(counts(rows, ref))
            first.append(counts(rows[:225], ref))
    assert len(all_rows) == 9900
    assert [key(r) for r in summary if r["exposed"] == 0] == [(42, 3)]
    verify_prior(all_rows, HERE.parent / "message_following_diagnostics/decision_level.csv", 512)
    if prior42:
        verify_prior(all_rows, prior42, 42)
    comparisons = []
    for period, tbl in [("all", summary), ("first_round", first)]:
        for l in range(4):
            rates = [x["selection_pct"] for x in tbl if x["multiplier"] == l and x["exposed"]]
            comparisons.append(
                dict(
                    period=period,
                    multiplier=l,
                    n_rates=len(rates),
                    mean_pct=statistics.mean(rates),
                    sem_pp=statistics.stdev(rates) / math.sqrt(len(rates)),
                )
            )
    write(out / "first_posts.csv", notes)
    write(out / "decisions.csv", all_rows)
    write(out / "table_s14.csv", summary)
    write(out / "first_round.csv", first)
    write(out / "means.csv", comparisons)
    print("Reconstructed 12 runs, 9900 decisions, 11 selection rates and 1 run without a post.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "reproduced")
    cli.add_argument(
        "--check-seed42", type=Path, help="Optional earlier 42 decision-level CSV for validation."
    )
    opts = cli.parse_args()
    main(opts.out, opts.check_seed42)
