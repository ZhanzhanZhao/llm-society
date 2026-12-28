import json
import re
import tempfile
from pathlib import Path
import unittest

from environment.grid import Grid
from experiments.compose import load_experiment
from experiments.decision import (
    visible_facts,
    fact_line,
    context_text,
    display_order,
    parse_proposal,
)
from experiments.runner import run_experiment, make_city
from llm.errors import ModelCallError
from observation.view import build_packet


def base():
    spec = load_experiment("configs/experiments/baseline.yaml")
    spec["layout"] = dict(
        kind="fixed",
        populations=[7, 5, 3, 1],
        num_blocks=4,
        capacity=8,
        utility_kind="paper",
        utility_m=0.5,
    )
    spec.update(max_steps=1, max_agents=1, convergence=None)
    return spec


class Model:
    def __init__(self, proposal="0", final="0", fail_confirm=False):
        self.proposal = proposal
        self.final = final
        self.fail_confirm = fail_confirm
        self.calls = []

    def configuration(self):
        return {"model": "test"}

    def sample_text(self, prompt, **kwargs):
        obj = {
            "intent": "stability",
            "reason": "I prefer stability over changing my present circumstances.",
        }
        if "Propose one available" in prompt:
            obj["move"] = self.proposal
        text = json.dumps(obj)
        self.calls.append(
            dict(
                prompt=prompt,
                content=text,
                parsed=None,
                finish_reason="stop",
                output_chars=len(text),
            )
        )
        return text

    def sample_choice(self, prompt, responses, **kwargs):
        if self.fail_confirm:
            self.calls.append(dict(prompt=prompt, ok=False, parsed=False, output_chars=0))
            raise ModelCallError("network", "test outage", {})
        mapping = dict(re.findall(r"\(([a-z])\) ([^\n]+)", prompt))
        letter = next(k for k, v in mapping.items() if v == self.final)
        self.calls.append(
            dict(prompt=prompt, content=letter, parsed=True, finish_reason="stop", output_chars=1)
        )
        return list(responses).index(letter), letter, {}


class DecisionTests(unittest.TestCase):
    def test_fact_density_uses_before_and_after_not_payoff(self):
        packet = {
            "origin": "0",
            "option_cards": {
                "0": {"density": 0.54, "self_reward": 0.96, "legal": True},
                "1": {
                    "density": 0.52,
                    "self_reward": 0.98,
                    "legal": True,
                    "d_self": 0.02,
                    "self_direction": "gain",
                },
            },
        }
        facts = visible_facts(packet, "1")
        self.assertAlmostEqual(facts["density_delta"], -0.02)
        self.assertEqual(facts["density_direction"], "lower")
        self.assertEqual(facts["self_direction"], "gain")
        self.assertIn("0.54 -> 0.52 (lower)", fact_line(facts))

    def test_masked_fields_remain_unknown_in_program_facts(self):
        spec = base()
        spec["state_visibility"]["fields"].update(density=False, others=False, collective=False)
        city = make_city(spec)
        p = build_packet(city, Grid(4), "R0", spec["state_visibility"], [], [], "", "none")
        for bid in p["option_cards"]:
            facts = visible_facts(p, bid)
            for key in (
                "density_before",
                "density_after",
                "density_delta",
                "d_others",
                "d_collective",
                "others_direction",
                "collective_direction",
            ):
                self.assertEqual(facts[key], "unknown")

    def test_hidden_city_changes_do_not_change_prompt(self):
        spec = base()
        spec["state_visibility"]["mode"] = "own"
        texts = []
        for counts in ([3, 2, 1, 2], [3, 1, 2, 2]):
            spec["layout"]["populations"] = counts
            city = make_city(spec)
            resident = next(i for i, b in city.locations.items() if b == "0")
            p = build_packet(city, Grid(4), resident, spec["state_visibility"], [], [], "", "none")
            p["agent_id"] = "fixed"
            texts.append(context_text(p, list(p["option_cards"])))
        self.assertEqual(*texts)

    def test_stage_shuffles_and_reproducibility(self):
        spec = base()
        city = make_city(spec)
        p = build_packet(city, Grid(4), "R0", spec["state_visibility"], [], [], "", "none")
        orders = []
        for step in range(20):
            p["step"] = step
            p["display_seed"] = 31
            first = display_order(p, "proposal")
            final = display_order(p, "confirm")
            self.assertEqual(first, display_order(p, "proposal"))
            self.assertEqual(set(first), set(final))
            orders.append((first, final))
        self.assertGreater(sum(a != b for a, b in orders), 12)

    def test_changed_choice_has_new_bound_explanation(self):
        spec = base()
        with tempfile.TemporaryDirectory() as tmp:
            result = run_experiment(spec, tmp, Model("0", "1"))
            self.assertEqual(result["status"], "completed")
            row = json.loads(next((Path(tmp) / "actions").glob("*.json")).read_text())
            self.assertEqual(row["reason_for_move"], "1")
            self.assertEqual(row["intent"]["for_move"], "1")
            self.assertEqual(row["proposal"]["move"], "0")
            self.assertEqual(row["reason_timing"], "after_revised_choice")
            self.assertEqual(
                [c["stage"] for c in row["calls"]], ["proposal", "confirm", "final_explanation"]
            )
            self.assertFalse(row["model_readout_measured"])
            self.assertFalse(row["altruism"]["intent_is_verified_motivation"])

    def test_network_resume_reuses_saved_proposal(self):
        spec = base()
        with tempfile.TemporaryDirectory() as tmp:
            failed = run_experiment(spec, tmp, Model(fail_confirm=True))
            self.assertEqual(failed["halt_reason"], "network_failure")
            restarted = Model("3", "0")
            done = run_experiment(spec, tmp, restarted, resume=True)
            self.assertEqual(done["status"], "completed")
            self.assertEqual(len(restarted.calls), 1)
            row = json.loads(next((Path(tmp) / "actions").glob("*.json")).read_text())
            self.assertEqual(row["proposal"]["move"], "0")
            self.assertEqual(row["final_move"], "0")

    def test_new_schema_is_short_and_strict(self):
        good = '{"move":1,"intent":"self","reason":"I prioritize my own payoff."}'
        self.assertEqual(parse_proposal(good, ["0", "1"])["move"], "1")
        labeled = '{"move":"Block 1","intent":"self","reason":"I prioritize my own payoff."}'
        self.assertEqual(parse_proposal(labeled, ["0", "1"])["move"], "1")
        for bad in (
            '{"move":true,"intent":"self","reason":"test"}',
            '{"move":"9","intent":"self","reason":"test"}',
            '{"move":"1","intent":"altruism","reason":"test"}',
        ):
            with self.assertRaises(ValueError):
                parse_proposal(bad, ["0", "1"])

    def test_personal_history_uses_executed_masked_fact(self):
        spec = base()
        spec.update(max_steps=2)
        spec["state_visibility"]["fields"].update(others=False, collective=False)
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment(spec, tmp, Model("0", "0"))
            cp = json.loads((Path(tmp) / "checkpoint.json").read_text())
            for memory in cp["memories"].values():
                for note in memory["events"]:
                    self.assertNotIn("d_others", note)
                    self.assertNotIn("d_collective", note)


if __name__ == "__main__":
    unittest.main()
