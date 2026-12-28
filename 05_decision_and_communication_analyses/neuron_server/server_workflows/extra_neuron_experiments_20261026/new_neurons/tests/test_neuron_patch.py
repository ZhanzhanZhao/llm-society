from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from lib.neuron_patch import patch_ffn_neurons


class DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layer = SimpleNamespace(mlp=SimpleNamespace(down_proj=nn.Linear(4, 2, bias=False)))
        self.model = SimpleNamespace(layers=[layer])


class NeuronPatchTests(unittest.TestCase):
    def test_replace_and_add_only_touch_last_position(self) -> None:
        model = DummyModel()
        module = model.model.layers[0].mlp.down_proj
        x = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        baseline = module(x)
        with patch_ffn_neurons(model, {0: ([1], [20.0])}, mode="replace"):
            replaced = module(x)
        expected = x.clone()
        expected[:, -1, 1] = 20.0
        self.assertTrue(torch.equal(replaced, module(expected)))
        self.assertTrue(torch.equal(replaced[:, :-1], baseline[:, :-1]))
        with patch_ffn_neurons(model, {0: ([2], [3.0])}, mode="add"):
            added = module(x)
        expected = x.clone()
        expected[:, -1, 2] += 3.0
        self.assertTrue(torch.equal(added, module(expected)))


if __name__ == "__main__":
    unittest.main()
