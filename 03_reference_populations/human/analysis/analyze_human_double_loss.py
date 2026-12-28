"""Read-only reconstruction of human moves; exact integer utility arithmetic."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
CAP = 22
TARGET = 11
SCALE = 44


def populations(text):
    return [int(v) for v in re.findall(r"-?\d+", text)]


def utility(n):
    return 4 * n if n <= TARGET else 66 - 2 * n


def welfare(p):
    return sum(n * utility(n) for n in p)


def evaluate(p, c, t):
    q = p.copy()
    if c != t:
        q[c] -= 1
        q[t] += 1
    ds = utility(q[t]) - utility(p[c])
    dc = welfare(q) - welfare(p)
    return q, ds, dc


def category(ds, dc, stay=False):
    if stay:
        return "stay"
    if ds < 0 and dc < 0:
        return "lose_lose"
    if ds < 0 and dc > 0:
        return "altruistic"
    if ds > 0 and dc < 0:
        return "egoistic"
    if ds > 0 and dc > 0:
        return "win_win"
    return "neutral"


def is_fill(p, c, t):
    return c != t and p[t] < TARGET and p[c] > p[t]


def parse_float_array(text):
    return [float(x) for x in text.strip("[]").replace(",", " ").split()]


def summarize(actions):
    counts = Counter(a["type"] for a in actions)
    moves = [a for a in actions if a["type"] != "stay"]
    ll = [a for a in actions if a["type"] == "lose_lose"]
    ll_fill = [a for a in ll if a["fill_toward_sparser"]]
    return {
        "decisions": len(actions),
        "moves": len(moves),
        "types": dict(counts),
        "lose_lose": len(ll),
        "lose_lose_participants": len({(a["session"], a["participant"]) for a in ll}),
        "lose_lose_fill": len(ll_fill),
        "lose_lose_fill_participants": len({(a["session"], a["participant"]) for a in ll_fill}),
        "lose_lose_not_fill": len(ll) - len(ll_fill),
        "lose_lose_to_empty": sum(a["population_destination"] == 0 for a in ll),
        "lose_lose_from_above_target_to_below": sum(
            a["population_origin"] > TARGET and a["population_destination"] < TARGET for a in ll
        ),
        "lose_lose_fill_from_target": sum(a["population_origin"] == TARGET for a in ll_fill),
        "fill": sum(a["fill_toward_sparser"] for a in actions),
        "costly_fill": sum(a["fill_toward_sparser"] and a["d_self"] < 0 for a in actions),
        "altruistic_fill": sum(a["fill_toward_sparser"] and a["type"] == "altruistic" for a in actions),
        "lose_lose_opportunities": sum(a["lose_lose_options"] > 0 for a in actions),
        "lose_lose_fill_opportunities": sum(a["lose_lose_fill_options"] > 0 for a in actions),
        "lose_lose_fill_uniform_expected": sum(
            a["lose_lose_fill_options"] / a["available_options"] for a in actions
        ),
        "lose_lose_fill_other_positive_options": sum(
            a["positive_collective_options"] > 0 for a in ll_fill
        ),
        "lose_lose_d_self_sum": sum(a["d_self"] for a in ll),
        "lose_lose_d_collective_sum": sum(a["d_collective"] for a in ll),
        "lose_lose_fill_d_self_sum": sum(a["d_self"] for a in ll_fill),
        "lose_lose_fill_d_collective_sum": sum(a["d_collective"] for a in ll_fill),
    }


def read_sessions():
    sessions = []
    for board, filename in ((False, "无留言板.csv"), (True, "有留言板.csv")):
        source = DATA / filename
        with source.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        reset_indices = [i for i, row in enumerate(rows) if row["student_id"] == "SYSTEM_RESET"]
        for map_index, reset in enumerate(reset_indices, 1):
            end = reset_indices[map_index] if map_index < len(reset_indices) else len(rows)
            subset = rows[reset + 1:end]
            init = populations(rows[reset]["occupied"])
            sid = f"{'board' if board else 'no_board'}_map{map_index}"
            aliases = {}
            agent_aliases = {}
            actions = []
            audits = Counter()
            state = init
            prev_time = None
            observed_agent_block = {}
            for order, row in enumerate(subset, 1):
                p = populations(row["occupied"])
                c, t = int(row["from_idx"]), int(row["to_idx"])
                assert len(p) == 9
                assert sum(p) == sum(init)
                assert all(0 <= n <= CAP for n in p)
                assert p[c] > 0
                assert t == c or p[t] < CAP
                assert p == state, (sid, order, "non-contiguous state")
                ts = datetime.fromisoformat(row["timestamp"])
                assert prev_time is None or ts >= prev_time
                prev_time = ts
                q, ds, dc = evaluate(p, c, t)
                typ = category(ds, dc, c == t)
                participant = aliases.setdefault(row["student_id"], f"P{len(aliases)+1:03d}")
                agent = agent_aliases.setdefault(row["agent_id"], f"A{len(agent_aliases)+1:03d}")
                if agent in observed_agent_block and observed_agent_block[agent] != c:
                    audits["agent_origin_mismatches"] += 1
                observed_agent_block[agent] = t
                opts = [
                    (b, *evaluate(p, c, b)[1:]) for b in range(9) if b == c or p[b] < CAP
                ]
                ll_opts = [b for b, s, v in opts if s < 0 and v < 0]
                ll_fill_opts = [b for b in ll_opts if is_fill(p, c, b)]
                # Logged option vectors can be stale; reconstruct gains from the pre-move snapshot.
                logged_s = parse_float_array(row["delta_us"])[t]
                logged_c = parse_float_array(row["delta_Us"])[t]
                if abs(logged_s - ds / SCALE) > 5e-5 or abs(logged_c - dc / SCALE) > 5e-5:
                    audits["logged_selected_gain_mismatches"] += 1
                    if typ == "lose_lose":
                        audits["lose_lose_logged_selected_gain_mismatches"] += 1
                if abs(float(row["u"]) - utility(p[c]) / SCALE) > 5e-5:
                    audits["logged_u_mismatches"] += 1
                if abs(float(row["U"]) - welfare(p) / SCALE) > 5e-5:
                    audits["logged_U_mismatches"] += 1
                actions.append({
                    "session": sid,
                    "source_csv_line": reset + order + 2,
                    "decision": order,
                    "timestamp_as_logged": row["timestamp"],
                    "round": int(row["turn"]) + 1,
                    "participant": participant,
                    "agent": agent,
                    "origin_block": c + 1,
                    "destination_block": t + 1,
                    "population_origin": p[c],
                    "population_destination": p[t],
                    "p_before": p,
                    "p_after": q,
                    "d_self": ds / SCALE,
                    "d_collective": dc / SCALE,
                    "type": typ,
                    "fill_toward_sparser": is_fill(p, c, t),
                    "available_options": len(opts),
                    "lose_lose_options": len(ll_opts),
                    "lose_lose_fill_options": len(ll_fill_opts),
                    "positive_collective_options": sum(v > 0 for _, _, v in opts),
                    "logged_d_self_selected": logged_s,
                    "logged_d_collective_selected": logged_c,
                    "logged_gain_matches": (
                        abs(logged_s - ds / SCALE) <= 5e-5 and abs(logged_c - dc / SCALE) <= 5e-5
                    ),
                })
                state = q
            assert sum(round(a["d_collective"] * SCALE) for a in actions) == (
                welfare(state) - welfare(init)
            )
            max_welfare = optimal_welfare(sum(init))
            sessions.append({
                "session": sid,
                "board": board,
                "map": map_index,
                "source": source.name,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "N": sum(init),
                "capacity": CAP,
                "participants": len(aliases),
                "agents": len(agent_aliases),
                "init": init,
                "final": state,
                "start_as_logged": subset[0]["timestamp"],
                "end_as_logged": subset[-1]["timestamp"],
                "initial_welfare": welfare(init) / SCALE,
                "final_welfare": welfare(state) / SCALE,
                "maximum_feasible_welfare": max_welfare / SCALE,
                "mean_final_utility": welfare(state) / SCALE / sum(init),
                "normalized_efficiency": welfare(state) / max_welfare,
                "optimal": welfare(state) == max_welfare,
                "empty_ever": any(0 in a["p_before"] or 0 in a["p_after"] for a in actions),
                "min_population_ever": min(min(a["p_before"]) for a in actions),
                "round_sizes": dict(Counter(a["round"] for a in actions)),
                "audits": dict(audits),
                "all": summarize(actions),
                "first_round": summarize([a for a in actions if a["round"] == 1]),
                "actions": actions,
            })
    return sessions


def optimal_welfare(n):
    """Integer dynamic programming, no assumption that even allocation is optimal."""
    best = [-math.inf] * (n + 1)
    best[0] = 0
    for _ in range(9):
        nxt = [-math.inf] * (n + 1)
        for used in range(n + 1):
            if best[used] == -math.inf:
                continue
            for count in range(min(CAP, n - used) + 1):
                nxt[used + count] = max(nxt[used + count], best[used] + count * utility(count))
        best = nxt
    return int(best[n])


def follow_events(session):
    events = []
    actions = session["actions"]
    for i, action in enumerate(actions):
        if action["type"] != "lose_lose":
            continue
        event = dict(action)
        c, t = action["origin_block"] - 1, action["destination_block"] - 1
        later = actions[i + 1:]
        inflows = [a for a in later if a["destination_block"] == t + 1 and a["origin_block"] != t + 1]
        reached = next((a for a in later if a["p_after"][t] >= TARGET), None)
        recovered = next((
            a for a in later if welfare(a["p_after"]) >= welfare(action["p_before"])
        ), None)
        next_move = next((a for a in later if a["type"] != "stay"), None)
        next_decision = next((a for a in later if a["agent"] == action["agent"]), None)
        final_agent_block = next(
            (a["destination_block"] for a in reversed(actions) if a["agent"] == action["agent"]),
            action["destination_block"],
        )
        relay = next((
            a for a in later if a["destination_block"] == c + 1
            and a["origin_block"] != c + 1 and a["population_origin"] > TARGET
        ), None)
        event.update({
            "later_inflows_to_destination": len(inflows),
            "destination_reaches_11_later": reached is not None,
            "decision_when_destination_reaches_11": reached["decision"] if reached else None,
            "decisions_until_destination_11": reached["decision"] - action["decision"] if reached else None,
            "destination_population_final": session["final"][t],
            "destination_net_change_after_entry": session["final"][t] - action["p_after"][t],
            "source_population_final": session["final"][c],
            "later_overfull_to_origin_move": relay["decision"] if relay else None,
            "system_welfare_recovers": recovered is not None,
            "decision_when_system_welfare_recovers": recovered["decision"] if recovered else None,
            "next_move_same_destination": (
                next_move["destination_block"] == t + 1 if next_move else None
            ),
            "final_agent_block": final_agent_block,
            "original_mover_final_utility_vs_before": (
                utility(session["final"][final_agent_block - 1]) - utility(action["population_origin"])
            ) / SCALE,
            "original_mover_has_later_decision": next_decision is not None,
            "original_mover_next_decision_utility_vs_before": (
                utility(next_decision["population_origin"]) - utility(action["population_origin"])
            ) / SCALE if next_decision else None,
        })
        events.append(event)
    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sessions = read_sessions()
    events = [e for s in sessions for e in follow_events(s)]
    aggregates = {}
    for board in (False, True):
        key = "board" if board else "no_board"
        selected = [s for s in sessions if s["board"] == board]
        actions = [a for s in selected for a in s["actions"]]
        ee = [e for e in events if e["session"] in {s["session"] for s in selected}]
        ff = [e for e in ee if e["fill_toward_sparser"]]
        aggregates[key] = {
            "all": summarize(actions),
            "first_round": summarize([a for a in actions if a["round"] == 1]),
            "logged_gain_matched_only": summarize([a for a in actions if a["logged_gain_matches"]]),
            "follow_up_fill": {
                "events": len(ff),
                "destination_reaches_11": sum(e["destination_reaches_11_later"] for e in ff),
                "destination_has_further_inflow": sum(e["later_inflows_to_destination"] > 0 for e in ff),
                "later_overfull_to_origin": sum(e["later_overfull_to_origin_move"] is not None for e in ff),
                "system_welfare_recovers": sum(e["system_welfare_recovers"] for e in ff),
                "mover_final_utility_at_least_initial": sum(
                    e["original_mover_final_utility_vs_before"] >= 0 for e in ff
                ),
                "mover_final_utility_strictly_better": sum(
                    e["original_mover_final_utility_vs_before"] > 0 for e in ff
                ),
            },
        }
    result = {
        "analysis_date": "2026-10-19",
        "utility": "u(rho)=2*rho for rho<=0.5, else 1.5-rho; total U=sum(n*u(n/22))",
        "strict_double_loss": "delta_u<0 and delta_U<0, exact rational arithmetic",
        "directed_fill": "move to block below 11 before move, from a strictly more populated block",
        "block_indices": "1-based in outputs",
        "participant_aliases": "assigned within session, cannot be joined across sessions",
        "timestamp_timezone": "session-relative times on an arbitrary reference date",
        "sessions": sessions,
        "aggregates": aggregates,
        "lose_lose_events": events,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "sessions": [{k: v for k, v in s.items() if k != "actions"} for s in sessions],
        "aggregates": aggregates,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
