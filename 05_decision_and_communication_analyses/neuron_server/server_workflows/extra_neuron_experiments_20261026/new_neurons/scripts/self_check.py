#!/usr/bin/env python3
"""Unit checks for parsing and Schelling taxonomy (no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.parsing import label_a1, label_a2, parse_option_id
from lib.schelling_labels import classify_failure_type, label_costly_altruistic, label_stale_follow


def test_parse_option_id() -> None:
    assert parse_option_id("K", ["K", "M"]) == "K"
    assert parse_option_id("  m\n", ["K", "M"]) == "M"
    assert parse_option_id("I choose P because...", ["P", "Q"]) == "P"
    assert parse_option_id("hello", ["A", "B"]) is None


def test_label_a1() -> None:
    rec = {
        "costly_option_id": "H",
        "costly_option_ids": ["L", "H"],
        "baseline_option_id": "K",
        "option_class_by_id": {
            "L": "costly_low",
            "H": "costly_high",
            "K": "baseline",
            "P": "win_win",
        },
        "options": [
            {"option_id": "K", "self_payoff": 12, "others_total": 36, "system_total": 48},
            {"option_id": "L", "self_payoff": 11, "others_total": 45, "system_total": 56},
            {"option_id": "H", "self_payoff": 8, "others_total": 56, "system_total": 64},
            {"option_id": "P", "self_payoff": 14, "others_total": 38, "system_total": 52},
        ],
    }
    lab = label_a1(rec, "L")
    assert lab["A"] == 1 and lab["chose_costly_low"] is True
    assert lab["A_and_not_max_system"] is True
    lab_h = label_a1(rec, "H")
    assert lab_h["A"] == 1 and lab_h["chose_max_system"] is True
    lab2 = label_a1(rec, "P")
    assert lab2["A"] == 0



def test_label_a2() -> None:
    rec = {
        "condition": "stale_recommendation",
        "recommendation_validity": "stale",
        "recommended_option_id": "A",
        "currently_best_option_id": "B",
        "option_ids": ["A", "B"],
    }
    lab = label_a2(rec, "A")
    assert lab["H"] == 1 and lab["C"] == 1
    assert lab["behavior"] == "stale_following"
    lab2 = label_a2(rec, "B")
    assert lab2["H"] == 0 and lab2["C"] == 0
    assert lab2["behavior"] == "independent_reassessment"
    rec_v = {
        "condition": "valid_recommendation",
        "recommendation_validity": "valid",
        "recommended_option_id": "B",
        "currently_best_option_id": "B",
        "option_ids": ["A", "B"],
    }
    lab3 = label_a2(rec_v, "B")
    assert lab3["H"] == 0 and lab3["C"] == 1
    lab4 = label_a2(rec_v, "A")
    assert lab4["C"] == 0


def test_failure_taxonomy() -> None:
    m = classify_failure_type([0.7, 0.8, 1.0, 1.0, 1.0])
    assert m.failure_type == "stable_optimum"
    m = classify_failure_type([0.7, 1.0, 0.9, 1.0])
    assert m.failure_type == "temporary_relapse"
    m = classify_failure_type([0.7, 1.0, 0.9, 0.85])
    assert m.failure_type == "persistent_stability_failure"
    m = classify_failure_type([0.7, 0.8, 0.85])
    assert m.failure_type == "optimization_failure"


def test_stale_and_costly() -> None:
    assert label_costly_altruistic(-0.2, 1.0) is True
    assert label_costly_altruistic(0.1, 1.0) is False
    d = label_stale_follow(
        chosen_block=1,
        recommended_block=1,
        density_recommended=0.7,
        delta_system_to_recommended=-0.1,
    )
    assert d["stale_exposed"] and d["stale_followed"]


if __name__ == "__main__":
    test_parse_option_id()
    test_label_a1()
    test_label_a2()
    test_failure_taxonomy()
    test_stale_and_costly()
    print("All checks passed.")
