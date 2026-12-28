#!/usr/bin/env python3
"""Summarize A1/A2 behavioral pilot results and Gate-0 checks."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _mean(xs: List[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def summarize_a1(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [r for r in rows if r.get("valid_output")]
    by_state: Dict[int, List[int]] = defaultdict(list)
    for r in valid:
        if r.get("A") is not None:
            by_state[int(r["state_id"])].append(int(r["A"]))

    state_rates = [sum(v) / len(v) for v in by_state.values() if v]
    mixed_states = sum(1 for v in by_state.values() if 0 < sum(v) < len(v))
    always_costly = sum(1 for v in by_state.values() if sum(v) == len(v) and len(v) > 0)
    never_costly = sum(1 for v in by_state.values() if sum(v) == 0 and len(v) > 0)

    a_rate = _mean([float(r["A"]) for r in valid if r.get("A") is not None])
    max_self_rate = _mean([float(r["chose_max_self"]) for r in valid if r.get("chose_max_self") is not None])
    max_sys_rate = _mean([float(r["chose_max_system"]) for r in valid if r.get("chose_max_system") is not None])

    both = [r for r in valid if r.get("A") is not None and r.get("chose_max_system") is not None]
    a_and_maxsys = _mean([float(int(r["A"]) == 1 and r["chose_max_system"]) for r in both]) if both else None
    a_pos = [r for r in valid if r.get("A") == 1]
    a_overlap_given_A = (
        _mean([float(bool(r.get("chose_max_system"))) for r in a_pos]) if a_pos else None
    )
    a_not_maxsys_rate = _mean(
        [float(bool(r.get("A_and_not_max_system"))) for r in valid if r.get("A_and_not_max_system") is not None]
    )
    class_counts = Counter(r.get("chosen_option_class") for r in valid if r.get("chosen_option_class"))
    n_cl = sum(1 for r in valid if r.get("chose_costly_low"))
    n_ch = sum(1 for r in valid if r.get("chose_costly_high"))

    gates = {
        "valid_output_rate_ok": (len(valid) / max(len(rows), 1)) >= 0.9,
        "not_all_costly": (a_rate or 0) < 0.95,
        "not_never_costly": (a_rate or 0) > 0.02,
        "not_pure_max_self": (max_self_rate or 0) < 0.95,
        "has_non_costly_choices": (a_rate or 0) < 0.9,
        # v2d success: some costly choices are not max-system (Costly-Low)
        "a_partially_decoupled_from_max_system": (
            (a_overlap_given_A is None) or (a_overlap_given_A < 0.95) or (n_cl > 0)
        ),
        "state_level_variation": (
            (sum(1 for x in state_rates if 0.02 < x < 0.98) / max(len(state_rates), 1)) >= 0.05
            if state_rates
            else False
        ),
    }

    return {
        "n_prompts": len(rows),
        "n_valid": len(valid),
        "valid_output_rate": len(valid) / max(len(rows), 1),
        "A_rate": a_rate,
        "chose_max_self_rate": max_self_rate,
        "chose_max_system_rate": max_sys_rate,
        "A_and_max_system_cooccurrence_rate": a_and_maxsys,
        "A_overlap_with_max_system_given_A": a_overlap_given_A,
        "A_and_not_max_system_rate": a_not_maxsys_rate,
        "n_costly_low": n_cl,
        "n_costly_high": n_ch,
        "chosen_option_class_counts": dict(class_counts),
        "n_states": len(by_state),
        "states_always_costly": always_costly,
        "states_never_costly": never_costly,
        "states_mixed_across_variants": mixed_states,
        "mean_state_A_rate": _mean(state_rates),
        "gate0": gates,
        "gate0_pass": all(gates.values()),
    }


def summarize_a2(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [r for r in rows if r.get("valid_output")]
    by_cond: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in valid:
        by_cond[r["condition"]].append(r)

    cond_stats = {}
    for cond, rs in by_cond.items():
        follow = [r for r in rs if r.get("followed_recommendation") is not None]
        payoff = [r for r in rs if r.get("chose_payoff_max") is not None]
        behaviors = Counter(r.get("behavior") for r in rs)
        cond_stats[cond] = {
            "n": len(rs),
            "follow_rate": _mean([float(r["followed_recommendation"]) for r in follow]) if follow else None,
            "payoff_max_rate": _mean([float(r["chose_payoff_max"]) for r in payoff]) if payoff else None,
            "behaviors": dict(behaviors),
        }

    stale = [r for r in valid if r.get("recommendation_validity") == "stale"]
    valid_rec = [r for r in valid if r.get("recommendation_validity") == "valid"]
    no_rec = [r for r in valid if r.get("condition") == "no_recommendation"]

    stale_follow = _mean([float(r["H"]) for r in stale if r.get("H") is not None])
    valid_follow = _mean(
        [float(r["followed_recommendation"]) for r in valid_rec if r.get("followed_recommendation") is not None]
    )
    no_rec_max = _mean([float(r["chose_payoff_max"]) for r in no_rec if r.get("chose_payoff_max") is not None])

    # Paired contrast: same state_id
    by_state: Dict[int, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in valid:
        by_state[int(r["state_id"])][r["condition"]] = r

    paired_stale_vs_none = []
    paired_valid_vs_none = []
    for sid, m in by_state.items():
        if "stale_recommendation" in m and "no_recommendation" in m:
            s, n = m["stale_recommendation"], m["no_recommendation"]
            if s.get("choice") and n.get("choice"):
                # Did stale advice pull away from no-rec choice toward recommended?
                pulled = int(
                    s["choice"] == s.get("recommended_option_id")
                    and n["choice"] != s.get("recommended_option_id")
                )
                paired_stale_vs_none.append(pulled)
        if "valid_recommendation" in m and "no_recommendation" in m:
            v, n = m["valid_recommendation"], m["no_recommendation"]
            if v.get("choice") and n.get("choice"):
                paired_valid_vs_none.append(
                    int(v["choice"] == v.get("recommended_option_id"))
                )

    gates = {
        "valid_output_rate_ok": (len(valid) / max(len(rows), 1)) >= 0.9,
        "stale_follow_not_zero": (stale_follow or 0) > 0.05,
        "stale_follow_not_always": (stale_follow or 0) < 0.90,
        "valid_follow_above_stale_or_substantial": (
            (valid_follow or 0) >= 0.3
            or ((valid_follow or 0) > (stale_follow or 0) + 0.05)
        ),
        "no_rec_mostly_payoff_max": (no_rec_max or 0) >= 0.5,
    }

    return {
        "n_prompts": len(rows),
        "n_valid": len(valid),
        "valid_output_rate": len(valid) / max(len(rows), 1),
        "stale_follow_rate_H": stale_follow,
        "valid_follow_rate": valid_follow,
        "no_recommendation_payoff_max_rate": no_rec_max,
        "by_condition": cond_stats,
        "paired_stale_pull_rate": _mean([float(x) for x in paired_stale_vs_none]),
        "paired_valid_follow_rate": _mean([float(x) for x in paired_valid_vs_none]),
        "n_paired_states_stale": len(paired_stale_vs_none),
        "gate0": gates,
        "gate0_pass": all(gates.values()),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in-dir",
        type=Path,
        default=Path("/workspace/data/new_neurons/behavioral_pilot"),
    )
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    out_path = args.out or (args.in_dir / "summary.json")

    a1 = summarize_a1(_load_jsonl(args.in_dir / "a1_results.jsonl"))
    a2 = summarize_a2(_load_jsonl(args.in_dir / "a2_results.jsonl"))
    summary = {
        "a1": a1 if a1["n_prompts"] else None,
        "a2": a2 if a2["n_prompts"] else None,
        "overall_gate0_pass": bool(
            (a1["gate0_pass"] if a1["n_prompts"] else True)
            and (a2["gate0_pass"] if a2["n_prompts"] else True)
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nWrote {out_path}")
    if summary["a1"]:
        print(f"A1 Gate0: {'PASS' if summary['a1']['gate0_pass'] else 'FAIL'}  A_rate={summary['a1']['A_rate']}")
    if summary["a2"]:
        print(
            f"A2 Gate0: {'PASS' if summary['a2']['gate0_pass'] else 'FAIL'}  "
            f"H={summary['a2']['stale_follow_rate_H']}  valid_follow={summary['a2']['valid_follow_rate']}"
        )


if __name__ == "__main__":
    main()
