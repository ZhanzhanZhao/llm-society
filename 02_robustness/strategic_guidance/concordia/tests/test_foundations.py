import itertools, random, unittest, os, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from environment.city import City
from environment.payoff import scenarios, optimal_reward
from experiments.compose import load_experiment
from llm.factory import build_model
from llm.local_model import LocalOpenAILanguageModel


def base():
    return load_experiment("configs/experiments/baseline.yaml")


class PayoffTests(unittest.TestCase):
    def test_independent_enumeration_of_all_options(self):
        rng = random.Random(9843)
        checked = 0
        for kind in ("paper", "triangular"):
            for m in (0.2, 0.5, 0.8):

                def u(n):
                    rho = n / 8
                    if kind == "triangular":
                        return 2 * rho if rho <= 0.5 else 2 - 2 * rho
                    return 2 * rho if rho <= 0.5 else 2 - m - 2 * (1 - m) * rho

                for _ in range(40):
                    pops = {str(i): rng.randrange(9) for i in range(4)}
                    for origin in pops:
                        if not pops[origin]:
                            continue
                        for target, card in scenarios(pops, origin, 8, m, kind=kind).items():
                            after = dict(pops)
                            after[origin] -= target != origin
                            after[target] += target != origin
                            ds = u(after[target]) - u(pops[origin])
                            dc = sum((n * u(n) for n in after.values())) - sum(
                                (n * u(n) for n in pops.values())
                            )
                            self.assertAlmostEqual(card["d_self"], ds)
                            self.assertAlmostEqual(card["d_collective"], dc)
                            self.assertAlmostEqual(card["d_others"], dc - ds)
                            checked += 1
        self.assertGreater(checked, 2500)

    def test_optimum_against_exhaustive_assignments(self):
        for kind in ("paper", "triangular"):
            for total in (1, 5, 10):
                from environment.payoff import collective_reward

                brute = max(
                    (
                        collective_reward(dict(enumerate(p)), 4, 0.5, kind)
                        for p in itertools.product(range(5), repeat=3)
                        if sum(p) == total
                    )
                )
                self.assertAlmostEqual(optimal_reward(total, 3, 4, 0.5, kind), brute)
        self.assertNotEqual(optimal_reward(1, 4, 8), 1)

    def test_function_changes_preview_and_execution_together(self):
        differences = []
        for kind in ("paper", "triangular"):
            city = City(
                {"0": 7, "1": 1, "2": 0, "3": 0},
                {**{f"R{i}": "0" for i in range(7)}, "R7": "1"},
                8,
                0.5,
                kind,
            )
            preview = city.preview("R0", "1")
            result = city.execute("R0", "1")
            for key in ("d_self", "d_others", "d_collective"):
                self.assertAlmostEqual(preview[key], result[key])
            differences.append(result["d_self"])
        self.assertNotEqual(*differences)


class AdapterTests(unittest.TestCase):
    def test_unknown_factor_settings_are_rejected(self):
        import yaml
        from experiments.paths import project_root

        original = yaml.safe_load(
            (project_root() / "configs/experiments/baseline.yaml").read_text()
        )
        original["layout"]["utility_typo"] = "unused"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(yaml.safe_dump(original))
            with self.assertRaisesRegex(ValueError, "Unknown factor"):
                load_experiment(path)

    def test_actual_parameters_and_first_format_failure(self):
        requests = []
        answers = iter(["not a choice", "a"])

        def create(**kwargs):
            requests.append(kwargs)
            message = SimpleNamespace(content=next(answers))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message, finish_reason="stop")],
                usage=None,
                model="verified_alias",
            )

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        model = LocalOpenAILanguageModel(
            model_name="configured",
            base_url="http://service.invalid",
            api_key="EXAMPLE",
            capabilities={"seed": True},
            temperature=0.23,
            top_p=0.61,
            seed=47,
            client=client,
        )
        (index, _, _) = model.sample_choice("Choose", ["a", "b"])
        self.assertEqual(index, 0)
        self.assertEqual([c["parsed"] for c in model.calls], [False, True])
        for request in requests:
            self.assertEqual(request["model"], "configured")
            self.assertEqual(request["temperature"], 0.23)
            self.assertEqual(request["top_p"], 0.61)
            self.assertEqual(request["seed"], 47)
            self.assertNotIn("response_format", request)

    def test_explicit_model_not_overridden_by_environment(self):
        with patch.dict(
            os.environ, {"LOCAL_LLM_MODEL": "wrong-model", "LOCAL_LLM_API_KEY": "test-only"}
        ):
            model = build_model(base())
        self.assertEqual(model.configuration()["model"], "qwen3-cuc4")
        self.assertNotIn("api_key", model.configuration())
