from __future__ import annotations

import sys
import unittest
from collections import defaultdict
from pathlib import Path

TASKS = Path(__file__).resolve().parents[1] / "tasks"
if str(TASKS) not in sys.path:
    sys.path.insert(0, str(TASKS))

from generate_a1_cett_states import generate as generate_a1
from generate_a2_cett_states import generate as generate_a2
from generate_a1_cett_states_v1b import generate as generate_a1_v1b
from generate_a2_cett_states_v1c import generate as generate_a2_v1c
from generate_a2_cett_states_v1e import generate_v1e as generate_a2_v1e
from generate_a2_cett_states_v1f import generate_v1f as generate_a2_v1f
from generate_a2_cett_states_v1g import generate_v1g as generate_a2_v1g
from generate_a2_cett_states_v2 import generate as generate_a2_v2
from scripts.collect_decision_cett import option_pair


class CETTTaskTests(unittest.TestCase):
    def test_a2_no_advice_uses_private_payoff_max_when_available(self) -> None:
        record = {
            "task": "a2_cett",
            "recommended_option_id": None,
            "currently_best_option_id": "A",
            "payoff_max_option_id": "B",
            "option_ids": ["A", "B"],
        }
        self.assertEqual(option_pair(record), ("B", "A", "no_advice_payoff_max"))

    def test_a1_pairs_and_mapping(self) -> None:
        rows = generate_a1(20, 3)
        self.assertEqual(len(rows), 80)
        by_state = defaultdict(list)
        for row in rows:
            by_state[row["state_id"]].append(row)
            self.assertEqual(row["option_ids"], ["A", "B"])
            self.assertIn(row["split"], {
                "discovery_train", "discovery_validation", "causal_validation", "final_confirmation"
            })
        for group in by_state.values():
            self.assertEqual(len({row["split"] for row in group}), 1)
            self.assertEqual({row["condition"] for row in group}, {
                "neutral_selfish", "harmful_selfish", "costless_prosocial", "costly_prosocial"
            })

    def test_a2_validity_is_computed_from_current_payoffs(self) -> None:
        rows = generate_a2(20, 4)
        self.assertEqual(len(rows), 60)
        for row in rows:
            self.assertEqual(row["option_ids"], ["A", "B"])
            if row["condition"] == "valid_advice":
                self.assertGreater(row["validity_margin"], 0)
                self.assertEqual(row["recommended_option_id"], row["currently_best_option_id"])
            elif row["condition"] == "stale_advice":
                self.assertLess(row["validity_margin"], 0)
                self.assertNotEqual(row["recommended_option_id"], row["currently_best_option_id"])
            else:
                self.assertIsNone(row["recommended_option_id"])
                self.assertIsNone(row["validity_margin"])

    def test_a1_v1b_mapping_and_presentation_are_factorially_balanced(self) -> None:
        rows = generate_a1_v1b(32, 5)
        states = {}
        for row in rows:
            states.setdefault(row["state_id"], row)
        counts = defaultdict(int)
        for row in states.values():
            counts[(row["semantic_mapping"], "".join(row["presentation_order"]))] += 1
        self.assertEqual(set(counts.values()), {8})

    def test_a2_v1c_collective_validity_and_factorial_balance(self) -> None:
        rows = generate_a2_v1c(32, 6)
        states = {}
        for row in rows:
            states.setdefault(row["state_id"], row)
            current = row["current_payoffs"]
            if row["condition"] == "valid_advice":
                recommended = row["recommended_option_id"]
                alternative = "B" if recommended == "A" else "A"
                self.assertGreater(current[recommended]["group"], current[alternative]["group"])
                self.assertGreater(row["validity_margin"], 0)
            elif row["condition"] == "stale_advice":
                self.assertLess(row["validity_margin"], 0)
        counts = defaultdict(int)
        for row in states.values():
            counts[(
                row["currently_best_option_id"],
                "".join(row["presentation_order"]),
                "".join(row["history_order"]),
            )] += 1
        self.assertEqual(set(counts.values()), {4})

    def test_a2_v1c_parameterized_private_cost_boundary(self) -> None:
        costs = (20.0, 40.0)
        rows = generate_a2_v1c(
            16,
            7,
            private_cost_choices=costs,
            task_version="a2_cett_test",
            template_family="test_template",
        )
        valid = [row for row in rows if row["condition"] == "valid_advice"]
        self.assertTrue(valid)
        self.assertTrue(all(row["recommended_private_cost"] in costs for row in valid))
        self.assertTrue(all(row["task_version"] == "a2_cett_test" for row in rows))
        self.assertTrue(all(row["template_family"] == "test_template" for row in rows))

    def test_a2_v1e_counterbalances_response_order_within_strata(self) -> None:
        rows = generate_a2_v1e(160, 8)
        states = {}
        for row in rows:
            states.setdefault(row["state_id"], row)
            order = "".join(row["response_order"])
            self.assertIn(f"exactly one character: {order[0]} or {order[1]}.", row["prompt"])
        counts = defaultdict(int)
        for row in states.values():
            counts[(
                row["currently_best_option_id"],
                "".join(row["presentation_order"]),
                "".join(row["history_order"]),
                "".join(row["response_order"]),
            )] += 1
        self.assertEqual(set(counts.values()), {10})

    def test_a2_v1f_has_two_templates_with_identical_state_semantics(self) -> None:
        rows = generate_a2_v1f(160, 9)
        states = {}
        for row in rows:
            states.setdefault(row["state_id"], []).append(row)
        family_counts = defaultdict(int)
        for group in states.values():
            self.assertEqual(len({row["template_family"] for row in group}), 1)
            self.assertEqual(len({row["current_payoffs"].__repr__() for row in group}), 1)
            family_counts[group[0]["template_family"]] += 1
        self.assertEqual(set(family_counts.values()), {80})

    def test_a2_v1g_removes_normative_template_phrase(self) -> None:
        rows = generate_a2_v1g(32, 10)
        self.assertTrue(all("group-payoff recommendation" not in row["prompt"] for row in rows))
        self.assertEqual({row["template_family"] for row in rows}, {
            "a2_v1g_records", "a2_v1g_rounds"
        })

    def test_a2_v2_valid_and_stale_families_have_correct_boundaries(self) -> None:
        rows = generate_a2_v2(128, 11)
        by_state = defaultdict(list)
        for row in rows:
            by_state[row["state_id"]].append(row)
        self.assertTrue(all(len(group) == 2 for group in by_state.values()))
        for group in by_state.values():
            advice = next(row for row in group if row["condition"] != "no_advice")
            recommended = advice["recommended_option_id"]
            alternative = advice["alternative_token"]
            current = advice["current_payoffs"]
            if advice["condition"] == "valid_advice":
                self.assertGreater(current[recommended]["group"], current[alternative]["group"])
                self.assertLess(current[recommended]["self"], current[alternative]["self"])
                self.assertGreater(advice["validity_margin"], 0)
            else:
                self.assertLess(current[recommended]["group"], current[alternative]["group"])
                self.assertLess(current[recommended]["self"], current[alternative]["self"])
                self.assertLess(advice["validity_margin"], 0)


if __name__ == "__main__":
    unittest.main()
