"""The clean checkout must be complete and reject retired configurations."""

import copy
import tempfile
import unittest
from pathlib import Path

import yaml

from experiments.compose import load_experiment
from experiments.paths import project_root
from experiments.runner import make_city, personality_for


class ReleaseTests(unittest.TestCase):
    def test_every_shipped_configuration_is_self_contained(self):
        for path in (project_root() / "configs/experiments").glob("*.yaml"):
            with self.subTest(config=path.name):
                spec = load_experiment(path)
                city = make_city(spec)
                self.assertEqual(len(city.locations), 225)
                self.assertEqual(spec["max_steps"], 10)
                self.assertIsInstance(personality_for(spec, "R0"), str)

    def test_old_protocol_and_fractional_round_limit_are_rejected(self):
        original = yaml.safe_load(
            (project_root() / "configs/experiments/baseline.yaml").read_text()
        )
        for field, value in [("prompt_version", "v5"), ("max_steps", 1.5), ("max_steps", 11)]:
            cfg = copy.deepcopy(original)
            cfg[field] = value
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "bad.yaml"
                p.write_text(yaml.safe_dump(cfg))
                with self.assertRaises(ValueError):
                    load_experiment(p)
