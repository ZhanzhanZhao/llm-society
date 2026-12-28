"""Reconstruct and audit saved migration sequences without modifying source data.

Public API: ``events, audit = load_run(source_path, seed)``.  Events contain
``record`` (the original saved record), ``agent_id``, ``round``, zero-based
``within_round``/``global_index``, and nine-element ``pre``/``post`` populations.

The documented engine sorts citizen IDs numerically then shuffles a fresh list
with Python's Random(seed + round).  Every event is checked against its saved
predecision populations and that citizen's independently tracked location.
Saved records contain round numbers, not execution timestamps.  In particular,
state validation alone cannot establish ordering within consecutive stay runs.
We report that limitation instead of inferring timestamps or inventing order.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import pickle
import random
import re
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "Code_modification/social_choice_export/conditional_probability_results.json"
DOCUMENTED_METHOD = "natural_fresh_seed_plus_round"
CACHE_DIR = Path("/private/tmp/qwen_cascade_cache")
CACHE_VERSION = 2
METHODS = (
    DOCUMENTED_METHOD,
    "lexical_fresh_seed_plus_round",
    "natural_persistent_seed_plus_round",
    "lexical_persistent_seed_plus_round",
    "natural_fixed",
    "lexical_fixed",
    "natural_fresh_seed_plus_round_minus_one",
    "natural_fresh_seed_plus_round_plus_one",
)


class OrderReconstructionError(ValueError):
    """No tested order agrees with all saved predecision states and origins."""

    def __init__(self, message, audit):
        super().__init__(message)
        self.audit = audit


def _id_key(agent_id):
    match = re.fullmatch(r"R(\d+)", agent_id)
    if not match:
        raise ValueError(f"Unexpected citizen identifier: {agent_id}")
    return int(match.group(1))


def _read_history(path):
    last_error = None
    raw = b""
    for attempt in range(4):
        before = path.stat()
        raw = path.read_bytes()
        after = path.stat()
        try:
            if len(raw) != after.st_size or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("Source metadata or read length changed during read")
            data = json.loads(raw)
            if not isinstance(data, dict) or not isinstance(data.get("migration_history"), list):
                raise ValueError("JSON does not contain a migration_history list")
            break
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            last_error = error
            if attempt < 3:
                time.sleep(2 ** attempt)
    else:
        raise ValueError(f"Invalid/inconsistent trajectory after four read attempts {path}: {type(last_error).__name__}; {len(raw)} bytes; first 16 bytes hex={raw[:16].hex()}") from last_error
    if data.get("agent_profile", {}).get("agent_id", path.stem) != path.stem:
        raise ValueError(f"Citizen identifier differs from filename: {path}")
    return path.stem, data["migration_history"], hashlib.sha256(raw).hexdigest(), raw


@lru_cache(maxsize=1)
def _manifest_digests():
    manifest = json.loads(DEFAULT_MANIFEST.read_text())
    return {str((PROJECT_ROOT / r["source"]).resolve()): r["source_sha256"] for r in manifest["runs"]}


def _cache_signature(source, paths, seed, overrides=None):
    checked = paths + [source / "simulation_state.json", source / "action_counts_with_steps.json"]
    if overrides:
        checked += [overrides[a] for a in sorted(overrides, key=_id_key)]
    stats = []
    for path in checked:
        if path.exists():
            st = path.stat()
            stats.append((str(path), st.st_size, st.st_mtime_ns))
    return (CACHE_VERSION, str(source.resolve()), int(seed), stats)


def _pre(record):
    context = record["context"]
    options = context.get("true_block_state", context.get("options_considered"))
    if options is None or set(options) != {str(i) for i in range(9)}:
        raise ValueError("A complete nine-block predecision state is required")
    populations = [int(options[str(i)]["population"]) for i in range(9)]
    if sum(populations) != 225 or not all(0 <= n <= 50 for n in populations):
        raise ValueError(f"Invalid predecision populations: {populations}")
    return populations


def _order(ids, rounds, seed, method):
    base = sorted(ids, key=_id_key) if method.startswith("natural") else sorted(ids)
    sequence = base[:]
    for round_id in rounds:
        if "persistent" not in method:
            sequence = base[:]
        if not method.endswith("fixed"):
            offset = -1 if method.endswith("minus_one") else 1 if method.endswith("plus_one") else 0
            random.Random(seed + round_id + offset).shuffle(sequence)
        yield round_id, sequence[:]


def _validate(records, rounds, initial_locations, initial_populations, seed, method):
    locations = initial_locations.copy()
    populations = initial_populations[:]
    events = []
    for round_id, sequence in _order(initial_locations, rounds, seed, method):
        for within_round, agent_id in enumerate(sequence):
            record = records[(round_id, agent_id)]
            expected = _pre(record)
            origin, target = int(record["from_block"]), int(record["to_block"])
            if expected != populations or locations[agent_id] != origin:
                return None, {
                    "valid": False,
                    "verified_prefix_events": len(events),
                    "first_mismatch": {
                        "round": round_id, "within_round": within_round,
                        "agent_id": agent_id,
                        "population_match": expected == populations,
                        "origin_match": locations[agent_id] == origin,
                        "expected_pre": expected, "reconstructed_pre": populations[:],
                    },
                }
            if not 0 <= target < 9 or (target != origin and populations[target] >= 50):
                raise ValueError(f"Invalid destination: round {round_id}, {agent_id}")
            if (record["decision"] == "move") != (target != origin):
                raise ValueError(f"Move/stay disagrees with destination: {agent_id}")
            before = populations[:]
            populations[origin] -= 1
            populations[target] += 1
            locations[agent_id] = target
            events.append({
                "record": record, "agent_id": agent_id, "round": round_id,
                "within_round": within_round, "global_index": len(events),
                "pre": before, "post": populations[:],
            })
        count = Counter(locations.values())
        if populations != [count[i] for i in range(9)]:
            raise ValueError("Tracked citizen locations disagree with populations")
    return events, {"valid": True, "verified_prefix_events": len(events)}


def _stay_ambiguity(events):
    groups = []
    current = []
    for event in events:
        if current and (event["round"] != current[-1]["round"] or event["pre"] != current[-1]["post"]):
            if len(current) > 1:
                groups.append(current)
            current = []
        if event["pre"] == event["post"]:
            current.append(event)
        else:
            if len(current) > 1:
                groups.append(current)
            current = []
    if len(current) > 1:
        groups.append(current)
    return {
        "consecutive_stay_groups_with_permutable_state_records": len(groups),
        "decisions_in_those_groups": sum(map(len, groups)),
        "largest_group": max(map(len, groups), default=0),
        "interpretation": "Documented schedule supplies the order; populations alone cannot identify order within these stay groups. This is not an exhaustive uniqueness proof.",
    }


def load_run(source_path, seed, trajectory_overrides=None):
    """Return (ordered events, audit); fail if no tested schedule fully verifies.

    ``trajectory_overrides`` optionally maps a citizen ID to an independently
    recovered original JSON file.  Overrides are explicit in the audit, affect
    cache identity/freshness, and NEVER modify the original source. The caller
    must verify ``source_sha256`` against the previously recorded whole-run hash.
    """
    source = Path(source_path)
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    paths = sorted((source / "trajectories").glob("R*.json"), key=lambda p: _id_key(p.stem))
    if len(paths) != 225:
        raise ValueError(f"Expected 225 citizen files, found {len(paths)}: {source}")
    overrides = {a: Path(p).resolve() for a, p in (trajectory_overrides or {}).items()}
    for agent_id, replacement in overrides.items():
        if agent_id not in {p.stem for p in paths} or replacement.stem != agent_id:
            raise ValueError(f"Invalid trajectory override identifier/path: {agent_id}, {replacement}")
    signature = _cache_signature(source, paths, seed, overrides)
    cache_key = str(source.resolve()) + ":" + str(int(seed))
    if overrides:
        cache_key += ":" + json.dumps({a: str(p) for a, p in overrides.items()}, sort_keys=True)
    cache_name = hashlib.sha256(cache_key.encode()).hexdigest()
    cache_path = CACHE_DIR / (cache_name + ".pickle")
    expected_digest = _manifest_digests().get(str(source.resolve()))
    cache_info = {
        "path": str(cache_path), "status": "available",
        "freshness_guard": "File size and mtime_ns for all 225 original trajectories, simulation_state.json, action_counts_with_steps.json, and any explicit recovered input files",
    }
    if cache_path.exists():
        try:
            with cache_path.open("rb") as handle:
                cached = pickle.load(handle)
            if cached.get("signature") == signature and (expected_digest is None or cached["audit"]["source_sha256"] == expected_digest):
                cached["audit"]["persistent_cache"] = cache_info
                cached["audit"]["manifest_source_sha256_match"] = expected_digest is not None
                return cached["events"], cached["audit"]
        except (OSError, ValueError, EOFError, pickle.UnpicklingError):
            pass
    with ThreadPoolExecutor(max_workers=8) as pool:
        loaded = list(pool.map(_read_history, [overrides.get(p.stem, p) for p in paths]))
    records = {}
    hashes = {}
    state_bytes = (source / "simulation_state.json").read_bytes()
    source_digest = hashlib.sha256(state_bytes)
    raw_source_digest = hashlib.sha256(state_bytes)
    override_audit = []
    for agent_id, history, digest, raw in loaded:
        hashes[agent_id] = digest
        source_digest.update((agent_id + ".json").encode())
        source_digest.update(raw)
        raw_source_digest.update((agent_id + ".json").encode())
        if agent_id in overrides:
            original_path = source / "trajectories" / (agent_id + ".json")
            original_bytes = original_path.read_bytes()
            raw_source_digest.update(original_bytes)
            override_audit.append({
                "agent_id": agent_id, "original_path": str(original_path),
                "replacement_path": str(overrides[agent_id]),
                "replacement_sha256": digest,
                "original_sha256": hashlib.sha256(original_bytes).hexdigest(),
                "original_size_bytes": len(original_bytes),
                "original_first_16_bytes_hex": original_bytes[:16].hex(),
            })
        else:
            raw_source_digest.update(raw)
        for record in history:
            key = (int(record["step"]), agent_id)
            if key in records:
                raise ValueError(f"Duplicate citizen-round record: {key}")
            records[key] = record
    rounds = sorted({key[0] for key in records})
    if not rounds or rounds != list(range(rounds[-1] + 1)):
        raise ValueError(f"Expected consecutive recorded rounds beginning at zero: {rounds}")
    ids = [agent_id for agent_id, _, _, _ in loaded]
    if len(records) != 225 * len(rounds) or any((r, a) not in records for r in rounds for a in ids):
        raise ValueError("Each recorded round must contain every citizen exactly once")
    initial_locations = {a: int(records[(rounds[0], a)]["from_block"]) for a in ids}
    initial_counts = Counter(initial_locations.values())
    initial_populations = [initial_counts[i] for i in range(9)]
    try:
        display_source = str(source.relative_to(PROJECT_ROOT))
    except ValueError:
        display_source = str(source)
    audit = {
        "source": display_source,
        "seed": int(seed), "citizens": 225, "rounds": rounds,
        "decisions": len(records), "initial_populations": initial_populations,
        "input_digest": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "source_sha256": source_digest.hexdigest(),
        "raw_source_sha256": raw_source_digest.hexdigest(),
        "trajectory_overrides": override_audit,
        "timestamp_available": False,
        "documented_engine": "Code_main/emergence_of_altruism-master/src/simulation/engine.py:546-555",
        "archived_corroboration": "Code_other/异质LLM社会_全部代码_20260914/local_supplements/emergence_of_altruism/review_20260908/src/simulation/engine.py:310-319",
        "order_candidates": {},
    }
    valid = {}
    for method in METHODS:
        events, check = _validate(records, rounds, initial_locations, initial_populations, int(seed), method)
        audit["order_candidates"][method] = check
        if events is not None:
            valid[method] = events
    if not valid:
        raise OrderReconstructionError(f"No tested schedule reproduces every saved state: {source}", audit)
    selected = DOCUMENTED_METHOD if DOCUMENTED_METHOD in valid else next(iter(valid))
    events = valid[selected]
    audit.update({
        "selected_order": selected, "documented_order_verified": selected == DOCUMENTED_METHOD,
        "valid_candidates": list(valid), "all_saved_pre_states_match": True,
        "all_citizen_origins_match": True, "final_populations": events[-1]["post"],
        "stay_order_ambiguity": _stay_ambiguity(events),
        "chronology_basis": "Deterministic engine schedule reconstructed from seed and round, validated against every saved predecision state and citizen location; no saved event timestamps or exhaustive uniqueness proof.",
    })
    counts_path = source / "action_counts_with_steps.json"
    if counts_path.exists():
        saved = json.loads(counts_path.read_text())
        observed = {r: Counter(records[(r, a)]["action_type"] for a in ids) for r in rounds}
        counts_match = len(saved) == len(rounds) and all(
            Counter({k: v for k, v in row["counts"].items() if v}) == observed.get(int(row["step"]))
            for row in saved
        )
        audit["saved_round_action_counts_match"] = counts_match
        if not counts_match:
            raise ValueError(f"Round action counts disagree with trajectory files: {source}")
    if signature != _cache_signature(source, paths, seed, overrides):
        raise ValueError(f"Source files changed while being read: {source}")
    if expected_digest is not None and audit["source_sha256"] != expected_digest:
        raise ValueError(f"Whole-run source hash differs from existing table manifest: {source}; expected {expected_digest}; read {audit['source_sha256']}")
    audit["manifest_source_sha256_match"] = expected_digest is not None
    audit["persistent_cache"] = cache_info
    CACHE_DIR.mkdir(exist_ok=True, parents=True)
    temporary_cache = cache_path.with_suffix(f".{os.getpid()}.tmp")
    with temporary_cache.open("wb") as handle:
        pickle.dump({"signature": signature, "events": events, "audit": audit}, handle, protocol=4)
    temporary_cache.replace(cache_path)
    return events, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--condition", choices=("Absent", "Present", "all"), default="Absent")
    parser.add_argument("--workers", type=int, default=4, help="Independent runs to read concurrently")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("order_audit.json"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = [r for r in manifest["runs"] if r["model_key"].lower() == args.model.lower() and (args.condition == "all" or r["condition"] == args.condition)]
    audits_by_index = {}

    def audit_row(row):
        try:
            _, audit = load_run(row["source"], row["seed"])
            audit["manifest_source_sha256_match"] = audit["source_sha256"] == row["source_sha256"]
        except OrderReconstructionError as error:
            audit = error.audit
            audit["error"] = str(error)
        except Exception as error:
            audit = {
                "source": row["source"], "seed": row["seed"],
                "decisions": row["decisions"], "error": str(error),
                "error_type": type(error).__name__, "documented_order_verified": False,
                "persistent_cache": {"status": "unavailable_due_to_integrity_error"},
            }
        audit["condition"] = row["condition"]
        return audit

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(audit_row, row): i for i, row in enumerate(rows)}
        for task in as_completed(tasks):
            index = tasks[task]
            audit = task.result()
            audits_by_index[index] = audit
            print(f"seed={audit['seed']} {audit['condition']}: documented_order_verified={audit.get('documented_order_verified', False)}, decisions={audit['decisions']}", flush=True)
            audits = [audits_by_index[i] for i in sorted(audits_by_index)]
            payload = {
                "model": args.model, "condition": args.condition,
                "n_runs": len(audits), "expected_runs": len(rows),
                "complete": len(audits) == len(rows),
                "decisions": sum(a["decisions"] for a in audits),
                "all_saved_pre_states_match": all(a.get("all_saved_pre_states_match", False) for a in audits),
                "all_citizen_origins_match": all(a.get("all_citizen_origins_match", False) for a in audits),
                "all_manifest_source_hashes_match": all(a.get("manifest_source_sha256_match", False) for a in audits),
                "raw_source_edits": False,
                "recovered_inputs_used": any(a.get("trajectory_overrides") for a in audits),
                "runs": audits,
            }
            args.output.write_text(json.dumps(payload, indent=2) + "\n")
    if len(audits) != len(rows) or not all(a.get("documented_order_verified") and a.get("manifest_source_sha256_match") for a in audits):
        raise SystemExit("At least one run did not verify the documented schedule; inspect the audit.")


if __name__ == "__main__":
    main()
