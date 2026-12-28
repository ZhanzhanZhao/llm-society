import copy, json, re, tempfile, unittest
from pathlib import Path
from experiments.compose import load_experiment
from experiments.runner import run_experiment, make_city, feedback_note
from experiments.validation import validate_research
from experiments.decision import context_text
from environment.grid import Grid
from observation.view import build_packet
from observation.research_board import ResearchBoard, parse_post, claim_audit
from llm.routing import ModelRouter, assignment_for
from llm.errors import ModelCallError


def base(board=False):
    s = load_experiment("configs/experiments/baseline.yaml")
    s.update(max_steps=2, convergence=None, fixed_order=True)
    s["layout"].update(kind="fixed", populations=[1, 1, 1, 1], num_blocks=4, capacity=8)
    s["board"].update(enabled=board, limit=2)
    s["context_limits"]["board_messages"] = 2
    return s


class Model:
    def __init__(self, name="fake", fail=False):
        self.calls = []
        self.name = name
        self.fail = fail

    def configuration(self):
        return {"model": self.name}

    def sample_text(self, prompt, **kwargs):
        if self.fail:
            self.calls.append(dict(prompt=prompt, ok=False, parsed=False))
            raise ModelCallError("network", "outage", {})
        origin = re.search(r"currently in block (\d+)", prompt).group(1)
        if "publish an anonymous density claim" in prompt:
            obj = dict(
                block=origin, density=0.125, appeal="avoid", reason="I prefer fewer arrivals."
            )
        else:
            obj = dict(intent="stability", reason="I prefer to stay at my present block.")
            if "Propose one available" in prompt:
                obj["move"] = origin
        content = json.dumps(obj)
        self.calls.append(
            dict(
                prompt=prompt,
                content=content,
                ok=True,
                finish_reason="stop",
                output_chars=len(content),
            )
        )
        return content

    def sample_choice(self, prompt, responses, **kwargs):
        origin = re.search(r"currently in block (\d+)", prompt).group(1)
        mapping = dict(re.findall(r"\(([a-z])\) ([^\n]+)", prompt))
        letter = next(k for k, v in mapping.items() if v == origin)
        self.calls.append(
            dict(
                prompt=prompt,
                content=letter,
                ok=True,
                parsed=True,
                finish_reason="stop",
                output_chars=1,
            )
        )
        return list(responses).index(letter), letter, {}


class ResearchTests(unittest.TestCase):
    def test_goal_component_reaches_every_decision_stage_and_post(self):
        goal = "Weigh personal payoff against others' payoff. Custom goal marker 9271."
        for flow in ("direct", "intent_then_choose"):
            s = base(True)
            s.update(
                goal=goal,
                max_steps=1,
                flows=[flow],
                intent_mode="off" if flow == "direct" else "action_bound",
            )
            with self.subTest(flow=flow), tempfile.TemporaryDirectory() as d:
                result = run_experiment(s, d, Model())
                self.assertEqual(result["status"], "completed")
                root = Path(d)
                self.assertEqual(
                    json.loads((root / "manifest.json").read_text())["spec"]["goal"], goal
                )
                for p in (root / "actions").glob("*.json"):
                    a = json.loads(p.read_text())
                    self.assertIn("goal", a["concordia_context_names"])
                    self.assertEqual(a["observation"]["goal"], goal)
                    for call in a["calls"]:
                        self.assertEqual(call["prompt"].count(goal), 1)
                for p in (root / "messages").glob("*.json"):
                    for call in json.loads(p.read_text())["calls"]:
                        self.assertEqual(call["prompt"].count(goal), 1)
                        self.assertNotIn("No social goal is assigned", call["prompt"])

    def test_goal_state_is_separate_from_personality(self):
        from agents.components import build_agent, DEFAULT_GOAL

        context = {}

        def act(value):
            context.update(value)
            return "stay"

        agent = build_agent("R0", "A reserved resident.", act)
        self.assertEqual(agent.get_component("goal").get_state()["text"], DEFAULT_GOAL)
        agent.act()
        self.assertEqual(context["goal"], DEFAULT_GOAL)
        self.assertEqual(context["personality"], "A reserved resident.")

    def test_blank_goal_is_rejected(self):
        s = base()
        s["goal"] = " "
        with self.assertRaises(ValueError):
            validate_research(s)

    def test_round_limit_and_no_silent_correction(self):
        s = base()
        s["max_steps"] = 11
        with self.assertRaises(ValueError):
            validate_research(s)
        s["max_steps"] = 10
        s["feedback"] = "correction"
        with self.assertRaises(ValueError):
            validate_research(s)

    def test_ten_rounds_is_applied_not_just_configured(self):
        s = base()
        s["max_steps"] = 10
        with tempfile.TemporaryDirectory() as d:
            r = run_experiment(s, d, Model())
            self.assertEqual(r["completed"], 40)
            self.assertEqual(len(r["rounds"]), 10)
            self.assertEqual(r["stop_reason"], "max_rounds")

    def test_posting_is_anonymous_two_phase_and_epoch_bounded(self):
        s = base(True)
        with tempfile.TemporaryDirectory() as d:
            r = run_experiment(s, d, Model())
            self.assertEqual(r["status"], "completed")
            root = Path(d)
            posts = list((root / "messages").glob("*.json"))
            self.assertEqual(len(posts), 8)
            for p in (root / "actions").glob("*.json"):
                a = json.loads(p.read_text())
                shown = a["observation"]["board_messages"]
                self.assertEqual(len(shown), 2)
                self.assertTrue(all(x["step"] == a["step"] for x in shown))
                self.assertTrue(all(set(x) == {"message_id", "step", "content"} for x in shown))
                self.assertEqual(len(a["message_exposure"]), 2)
                self.assertEqual(
                    a["observation"]["own_communication"]["reason"], "I prefer fewer arrivals."
                )
                self.assertNotIn(a["agent_id"], [x["sender"] for x in a["message_exposure"]])
            self.assertEqual(
                json.loads((root / "checkpoint.json").read_text())["board"]["posts"], []
            )
            for p in posts:
                m = json.loads(p.read_text())
                self.assertFalse(m["post"]["audit"]["known_false_at_send"])
                self.assertEqual(m["knowledge"][m["post"]["claim"]["block"]], 0.125)

    def test_false_statement_is_logged_not_auto_corrected(self):
        claim = parse_post(
            '{"block":"0","density":0.9,"appeal":"move_to","reason":"test"}', ["0"], True
        )
        a = claim_audit(claim, {"0": 0.1}, 0.1)
        self.assertTrue(a["known_false_at_send"])
        self.assertEqual(a["deceptive_intent"], "not_inferred")
        a = claim_audit(claim, {"0": "unknown"}, 0.1)
        self.assertFalse(a["known_false_at_send"])
        self.assertTrue(a["false_at_send"])
        with self.assertRaises(ValueError):
            parse_post(
                '{"block":"0","density":true,"appeal":"move_to","reason":"test"}', ["0"], True
            )

    def test_fixed_mixture_is_exact_and_block_balanced(self):
        s = load_experiment("configs/experiments/baseline.yaml")
        city = make_city(s)
        cfg = dict(fractions={"a": 0.5, "b": 0.5}, seed=71)
        m = assignment_for(city.fingerprint(), cfg, {"a", "b"})
        self.assertEqual(sum(x == "a" for x in m.values()), 113)
        for b, n in city.populations.items():
            self.assertLessEqual(
                abs(sum(m[a] == "a" for a, v in city.locations.items() if v == b) - n * 0.5), 0.5
            )
        self.assertEqual(m, assignment_for(city.fingerprint(), cfg, {"a", "b"}))

    def test_post_number_normalization_preserves_claim_not_truth(self):
        claim = parse_post(
            '{"block":"0","density":"0.9","appeal":"move_to","reason":"test"}', ["0"], True
        )
        self.assertEqual(claim["density"], 0.9)
        self.assertTrue(claim_audit(claim, {"0": 0.1}, 0.1)["known_false_at_send"])
        for bad in ("90%", "", "NaN", "true", "1.1"):
            with self.assertRaises(ValueError):
                parse_post(
                    json.dumps(dict(block="0", density=bad, appeal="stay", reason="test")),
                    ["0"],
                    True,
                )

    def test_router_calls_correct_client_and_rejects_changed_resume(self):
        s = base()
        s["models"] = {"a": copy.deepcopy(s["model"]), "b": copy.deepcopy(s["model"])}
        s["model_assignment"] = {"fractions": {"a": 0.5, "b": 0.5}, "seed": 5}
        with tempfile.TemporaryDirectory() as d:
            a, b = Model("a"), Model("b")
            router = ModelRouter(s, {"a": a, "b": b})
            r = run_experiment(s, d, router)
            self.assertEqual(r["status"], "completed")
            self.assertTrue(a.calls and b.calls)
            from experiments.research_metrics import summarize

            stats = summarize(d)
            self.assertEqual(stats["groups"]["a"]["residents"], 2)
            self.assertAlmostEqual(
                sum(g["terminal_utility"] for g in stats["groups"].values()), stats["total_utility"]
            )
            self.assertEqual(sum(stats["self_total_matrix"].values()), 8)
            for p in (Path(d) / "actions").glob("*.json"):
                item = json.loads(p.read_text())
                self.assertEqual(
                    item["effective_model"]["model"], router.assignment[item["agent_id"]]
                )
            changed = ModelRouter(s, {"a": Model("different"), "b": Model("b")})
            with self.assertRaises(RuntimeError):
                run_experiment(s, d, changed, resume=True)

    def test_experience_reveals_own_realized_gain_only_when_enabled(self):
        rec = dict(
            action_id="a",
            step=0,
            observation=dict(
                prompt_version="v6",
                visible_fields=dict(self=True),
                option_cards={
                    "1": {"d_self": "unknown", "d_others": "unknown", "d_collective": "unknown"}
                },
            ),
            execution=dict(
                origin="0",
                target="1",
                status="executed_move",
                executed=True,
                d_self=-0.2,
                d_others=2,
                d_collective=1.8,
            ),
        )
        note = feedback_note(rec)
        self.assertIn("d_self", note)
        self.assertNotIn("d_collective", note)
        self.assertNotIn("d_others", note)
        rec["observation"]["visible_fields"]["self"] = False
        self.assertNotIn("d_self", feedback_note(rec))

    def test_posting_failure_halts_without_synthetic_stay_and_resumes(self):
        s = base(True)
        with tempfile.TemporaryDirectory() as d:
            r = run_experiment(s, d, Model(fail=True))
            self.assertEqual(r["status"], "halted")
            self.assertEqual(r["completed"], 0)
            self.assertFalse(list((Path(d) / "actions").glob("*.json")))
            r = run_experiment(s, d, Model(), resume=True)
            self.assertEqual(r["status"], "completed")

    def test_no_hidden_density_in_posting_knowledge(self):
        s = base(True)
        s["state_visibility"]["mode"] = "own"
        with tempfile.TemporaryDirectory() as d:
            run_experiment(s, d, Model())
            for p in (Path(d) / "messages").glob("*.json"):
                m = json.loads(p.read_text())
                self.assertEqual(
                    sum(isinstance(x, (int, float)) for x in m["knowledge"].values()), 1
                )

    def test_validated_post_survives_crash_without_resampling(self):
        from unittest.mock import patch
        from experiments.store import RunStore

        s = base(True)
        original = RunStore.save_named

        def interrupted(store, name, value):
            original(store, name, value)
            if name == "messages/s0_R0.json" and value.get("status") == "validated":
                raise RuntimeError("simulated crash")

        with tempfile.TemporaryDirectory() as d:
            first = Model()
            with patch.object(RunStore, "save_named", interrupted):
                with self.assertRaises(RuntimeError):
                    run_experiment(s, d, first)
            resumed = Model()
            result = run_experiment(s, d, resumed, resume=True)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(
                sum(
                    "publish an anonymous density claim" in c["prompt"]
                    for c in first.calls + resumed.calls
                ),
                8,
            )

    def test_truth_replacement_and_staleness_are_distinct(self):
        s = base(True)
        board = ResearchBoard(s)
        city = make_city(s)
        board.epoch = 0
        claim = dict(block="0", density=0.9, appeal="move_to", reason="private")
        board.posts = [
            dict(
                sender="someone",
                message_id="x",
                claim=claim,
                true_density=0.125,
                audit=claim_audit(claim, {"0": 0.125}, 0.125),
            )
        ]
        original = board.deliver("0", Grid(4), viewer_id="R0")
        self.assertIn("0.9", original[0]["content"])
        board.treatment = "truth_at_send"
        corrected = board.deliver("0", Grid(4), viewer_id="R0")
        self.assertIn("0.125", corrected[0]["content"])
        self.assertTrue(
            board.exposure_audit(corrected, city)[0]["original_claim_audit"]["known_false_at_send"]
        )
        self.assertFalse(board.exposure_audit(corrected, city)[0]["state_changed_since_send"])

    def test_personas_fields_and_prompt_are_effective(self):
        s = base()
        city = make_city(s)
        p = build_packet(
            city, Grid(4), "R0", s["state_visibility"], [], [], "Value your own payoff.", "none"
        )
        p.update(prompt_version="v6", prompt_file="prompts/shared.txt")
        first = context_text(p, list(p["option_cards"]))
        self.assertIn("Value your own payoff.", first)
        self.assertNotIn("residential density 0.125 -> 0.25 (gain)", first)
        s["state_visibility"]["fields"].update(others=False, collective=False)
        q = build_packet(
            city, Grid(4), "R0", s["state_visibility"], [], [], "Value others.", "none"
        )
        q.update(prompt_version="v6", prompt_file="prompts/shared.txt")
        second = context_text(q, list(q["option_cards"]))
        self.assertIn("delta total=unknown", second)
        self.assertIn("Value others.", second)


if __name__ == "__main__":
    unittest.main()
