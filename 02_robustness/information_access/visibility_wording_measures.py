"""Recompute the information-access and prompt-wording measures from the Chichen handoff.

Run with Python, NumPy and SciPy from anywhere in this checkout. No model calls.
"""
import os
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).with_name("replay_inputs.zip")
OUTPUT = Path(os.environ.get("LLM_SOCIETY_OUTPUT", ".")) / "visibility_wording_measures.json"
sys.path.insert(0, str(ROOT / "01_main_experiment" / "code"))
from candidate_events import event
from conditional_probability import categories, macro_metrics, STRICT_CATEGORIES
from fit_fixed_beta import compare_fits
from welfare_recovery import recovery

CATEGORIES = {"altruistic": "Altruistic Sacrifice", "win_win": "Win-Win",
              "egoistic": "Selfish Gain", "lose_lose": "Lose-Lose"}


def read_json(archive, member):
    return json.loads(archive.read(member))


def check_close(value, expected):
    if value is None or expected is None:
        assert value is expected
    else:
        assert math.isclose(value, expected, abs_tol=1e-7), (value, expected)


def objective_categories(record):
    # All nine blocks may be attempted. A hidden block is therefore a possible
    # destination even when the prompt does not show the corresponding utilities.
    ctx = record["context"]
    menu_record = dict(record, context=dict(ctx, options_considered=ctx.get("true_block_state", ctx["options_considered"])))
    return categories(menu_record)


def replay(archive, row):
    state = read_json(archive, "simulation_state.json")
    config = read_json(archive, "effective_config.json")["simulation"]
    assert state["n_failed_decisions"] == 0
    assert config["random_seed"] == 42
    assert row["protocol"] != "optional_board" or (
        config["max_steps"] == 12 and config["convergence"] == {"window_size": 3, "threshold": 0.9})
    end = state["last_completed_step"]
    convergence = state["convergence_step"]
    endpoint = convergence if convergence is not None and convergence >= 0 else end
    step_log = read_json(archive, "step_log.json")
    assert list(range(end + 1)) == [r["step"] for r in step_log]
    order = [[action['resident_id'] for action in rnd['actions']] for rnd in step_log]
    assert all(len(rnd) == len(set(rnd)) == 225 for rnd in order)
    stats = {c: {"selected": 0, "opportunities": 0, "uniform_baseline_sum": 0.0} for c in CATEGORIES}
    histories, first_round = [], []
    zero_moves = blocked_attempts = 0
    moves_per_round = [0] * (end + 1)

    for i in range(225):
        agent = "R" + str(i)
        history = read_json(archive, f"trajectories/{agent}.json")["migration_history"]
        assert [h["step"] for h in history] == list(range(end + 1))
        histories.append(history)
        first_round.append(event(history[0], agent))
        for h in history:
            target = str(h["to_block"])
            moved = target != str(h["from_block"])
            moves_per_round[h["step"]] += int(moved)
            attempted = str(h.get("attempted_block", target))
            if attempted != target:
                assert not moved and h["context"]["true_block_state"][attempted]["population"] == 50
                blocked_attempts += 1
            menu = objective_categories(h)
            if moved and menu[target] not in STRICT_CATEGORIES:
                zero_moves += 1
                continue
            counts = Counter(c for c in menu.values() if c in STRICT_CATEGORIES)
            denominator = sum(counts.values()) + 1
            for c, category in CATEGORIES.items():
                if counts[category]:
                    stats[c]["opportunities"] += 1
                    stats[c]["uniform_baseline_sum"] += counts[category] / denominator
                    stats[c]["selected"] += int(moved and menu[target] == category)
    for c, v in stats.items():
        n = v["opportunities"]
        v["excess_pp"] = 100 * (v["selected"] - v["uniform_baseline_sum"]) / n if n else None
        if c in row["metrics"].get("ec", {}):
            for key, expected in row["metrics"]["ec"][c].items():
                check_close(v[key], expected)
    assert sum(moves_per_round) == row["metrics"]["moves"]
    stopped = (end + 1 >= 3 and all(n <= 22 for n in moves_per_round[-3:]))
    capped = row["protocol"] == "optional_board" and not stopped
    assert not capped or end + 1 == config["max_steps"]
    if capped:
        endpoint = end
    macro = macro_metrics(histories, endpoint)
    last = macro_metrics(histories, end)
    check_close(last["poa"], row["metrics"]["eta"])
    fit = compare_fits(first_round)["free_beta"]
    if fit["n_stays"] == len(first_round):
        # All stays can be fit by the stay intercept alone; no revealed tradeoff.
        fit["alpha"] = None
        fit["identified"] = False
    status = ("unidentified" if not fit["identified"] else "optimizer_failed"
              if not fit["optimizer_success"] else "boundary" if fit["alpha_on_boundary"] else "interior")
    return dict(
        R=recovery(macro["poa"]), R_last=recovery(last["poa"]),
        R_source=("convergence_step" if convergence is not None and convergence >= 0 and not capped
                  and config["stop_condition"] != "fixed_steps" else "last_recorded_step"),
        capped_without_stopping_criterion=capped if row["protocol"] == "optional_board" else None,
        moves_per_round=moves_per_round,
        endpoint_round=endpoint + 1, final_round=end + 1,
        final_population=last["populations"], endpoint_population=macro["populations"],
        first_turn_order_sha256=hashlib.sha256(json.dumps(order[0]).encode()).hexdigest(),
        alpha=fit["alpha"], alpha_status=status, fit=fit, choice_counts=stats,
        excluded_zero_moves=zero_moves, blocked_attempts=blocked_attempts,
    )


def main():
    runs = []
    with ZipFile(SOURCE) as archive:
        manifest_name, = (k for k in archive.namelist() if k.endswith("/02_data/experiment_manifest.json"))
        prefix = manifest_name.split("02_data/")[0]
        manifest = read_json(archive, manifest_name)
        for row in manifest["runs"]:
            metrics = row["metrics"]
            data = archive.read(prefix + row["replay_archive"])
            assert hashlib.sha256(data).hexdigest() == row["replay_archive_sha256"]
            with ZipFile(io.BytesIO(data)) as nested:
                agents = read_json(nested, "agents_init.json")
                positions = {a.get("agent_id", f"R{i}"): str(a["residence"]) for i, a in enumerate(agents)}
                assert len(positions) == 225
                if row["raw_status"] == "complete_local_replay":
                    measured = replay(nested, row)
                else:
                    assert row["model"] == "Qwen3-8B" and row["visibility"] == "all" and row["prompt_variant"] == "original"
                    measured = dict(R=recovery(metrics["eta"]), R_last=recovery(metrics["eta"]),
                                    R_source="archived_final_only", endpoint_round=None, capped_without_stopping_criterion=False,
                                    final_round=metrics["rounds"], alpha=None, alpha_status="missing_trajectory",
                                    fit=None, choice_counts=metrics["ec"])
            if "R" in metrics:
                check_close(measured["R_last"], metrics["R"])
            output = {k: row[k] for k in ("run_id", "model", "visibility", "board", "protocol", "seed", "cohorts", "raw_status")}
            output.update(prompt=row["prompt_variant"], decisions=metrics["decisions"], moves=metrics["moves"],
                          initial_map_sha256=hashlib.sha256(json.dumps(positions, sort_keys=True).encode()).hexdigest(),
                          bias_pp={k: v["excess_pp"] for k, v in measured["choice_counts"].items()}, **measured)
            runs.append(output)
            print(output["run_id"], output["R"], output["alpha"], flush=True)
    assert len(set(r["initial_map_sha256"] for r in runs)) == 1
    assert len(runs) == len({r["run_id"] for r in runs}) == 39
    OUTPUT.write_text(json.dumps({
        "source": str(SOURCE.relative_to(ROOT)),
        "measures": {
            "R": "Main recovery ratio at the recorded convergence step (last round when absent); two explicitly marked summary-only runs have only final R.",
            "R_last": "Recovery at last recorded round.",
            "alpha": "First recorded round, executed destinations and stays, feasible full-state menus including zero-change moves; bounded free-beta/free-gamma fit. With partial visibility the fit describes association with objective utilities, including hidden consequences; unsuccessful attempts to enter full blocks are recorded as executed stays.",
            "bias_pp": "All-round opportunity-conditioned choice minus uniform choice among strict nonzero feasible moves plus stay, times 100. Physical opportunities include feasible destinations outside direct visibility. A blocked attempt is recorded as an executed stay.",
        }, "runs": runs}, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
