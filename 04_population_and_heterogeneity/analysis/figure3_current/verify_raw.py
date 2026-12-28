"""Replay the two recorded log formats in memory. No archive members are extracted."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import PurePosixPath
from zipfile import ZipFile


class Menus:
    """Use integer multiples of 1/(2H) so that strict utility changes exclude exact ties."""

    def __init__(self, n):
        self.n, self.h = n, 2 * n // 9
        self.u = [min(4 * p, 3 * self.h - 2 * p) for p in range(self.h + 1)]
        self.eligible = self.chosen = self.decisions = 0
        self.expected = 0.0

    def observe(self, counts, origin, target, visible):
        self.decisions += 1
        p = counts[origin]
        if sum(counts) != self.n or p <= 0 or min(counts) < 0 or max(counts) > self.h:
            raise ValueError("Invalid menu")
        u = self.u
        valid = {origin}  # Staying remains in the uniform menu.
        sacrifices = set()
        for j in visible:
            q = counts[j]
            if j == origin or q == self.h:
                continue
            own = u[q + 1] - u[p]
            total = ((p - 1) * u[p - 1] - p * u[p] +
                     (q + 1) * u[q + 1] - q * u[q])
            if own and total:
                valid.add(j)
                if own < 0 < total:
                    sacrifices.add(j)
        if target in valid and sacrifices:
            self.eligible += 1
            self.chosen += int(target in sacrifices)
            self.expected += len(sacrifices) / len(valid)

    def compare(self, r, final):
        if final != json.loads(r.final_blocks) or self.eligible != r.opportunities:
            raise ValueError(f"Occupancies or eligible decisions differ for {r[:3]}")
        if self.eligible:
            pp = 100 * (self.chosen - self.expected) / self.eligible
            if not math.isclose(pp, r.sacrifice_bias_pp, abs_tol=1e-9, rel_tol=0):
                raise ValueError(f"Sacrifice bias differs for {r[:3]}")
        return self.decisions


def verify_small(r, zips):
    for archive, prefix in zips:
        ref = prefix + r.run_id + "/step_log.json"
        if ref in archive.NameToInfo:
            break
    else:
        raise FileNotFoundError(r.run_id)
    menus = Menus(r.population)
    counts = None
    for step in json.loads(archive.read(ref)):
        if len(step["actions"]) != r.population:
            raise ValueError(f"Incomplete round for {r[:3]}")
        for act in step["actions"]:
            before = [round(d * menus.h) for d in act["density_before"]]
            a, b = (int(act[k].split()[0]) for k in ("from", "move"))
            if counts is not None and before != counts:
                raise ValueError(f"Discontinuous actions for {r[:3]}")
            counts = before
            menus.observe(counts, a, b, range(9))
            counts[a] -= 1
            counts[b] += 1
            if counts != [round(d * menus.h) for d in act["density_after"]]:
                raise ValueError(f"Unexpected post-move state for {r[:3]}")
    return menus.compare(r, counts)


def verify_main(r, archive, paths, record):
    menus = Menus(225)
    state = archive.read(r.run_id + "/simulation_state.json")
    endpoint = json.loads(state).get("convergence_step")
    digest = hashlib.sha256(state)
    locations = Counter()
    if len(paths) != 225:
        raise ValueError(f"Expected 225 resident histories for {r[:3]}")
    for path in sorted(paths, key=lambda p: int(PurePosixPath(p).stem[1:])):
        data = archive.read(path)
        digest.update(PurePosixPath(path).name.encode())
        digest.update(data)
        history = json.loads(data)["migration_history"]
        location = int(history[0]["from_block"])
        for rec in sorted(history, key=lambda x: x["step"]):
            c = rec["context"]
            visible = c["options_considered"]
            state = c.get("true_block_state") or visible
            counts = [int(state[str(i)]["population"]) for i in range(9)]
            a, b = int(rec["from_block"]), int(rec["to_block"])
            menus.observe(counts, a, b, map(int, visible))
            if endpoint is None or endpoint < 0 or rec["step"] <= endpoint:
                location = b
        locations[location] += 1
    if (digest.hexdigest() != record["source_sha256"] or menus.decisions != record["decisions"]
            or menus.chosen != record["categories"]["altruistic"]["selected"]):
        raise ValueError(f"Main trajectory or choice count check failed: {r[:3]}")
    return menus.compare(r, [locations[i] for i in range(9)])


def verify(root, runs):
    source = root / "04_population_and_heterogeneity/raw_runs"
    main = root / "01_main_experiment"
    records = {row["source"]: row for row in
               json.loads((main / "results/excess_choice_results.json").read_bytes())["runs"]}
    with ExitStack() as stack:
        small = [
            (stack.enter_context(ZipFile(source / "size_and_personality_runs.zip")),
             "LLM_Society_Data_Code/big_five_personality/results/"),
            (stack.enter_context(ZipFile(source / "city_size_additional_logs.zip")), "results/"),
        ]
        archive = stack.enter_context(ZipFile(main / "data/runs.zip"))
        paths = defaultdict(list)
        for p in archive.namelist():
            if "/trajectories/R" in p and p.endswith(".json"):
                paths[p.split("/trajectories/")[0]].append(p)
        counts = Counter()
        for r in runs:
            if r.population == 225:
                n = verify_main(r, archive, paths[r.run_id], records[r.run_id])
            else:
                n = verify_small(r, small)
            counts[r.population] += n
    print(f"Verified {len(runs)} runs and {sum(counts.values())} decisions. Decisions by size: {dict(counts)}")
