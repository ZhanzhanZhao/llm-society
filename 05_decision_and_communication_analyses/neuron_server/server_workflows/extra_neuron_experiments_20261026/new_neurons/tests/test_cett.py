from __future__ import annotations

import unittest

import torch

from lib.cett import compute_cett, explicit_single_neuron_contribution_norm


class ComputeCETTTests(unittest.TestCase):
    def test_matches_explicit_masking(self) -> None:
        torch.manual_seed(7)
        weight = torch.randn(5, 11)
        z = torch.randn(3, 11)
        output = torch.nn.functional.linear(z, weight)
        result = compute_cett(z, output, weight)
        denominator = output.norm(dim=-1)
        for neuron in range(z.shape[-1]):
            explicit = explicit_single_neuron_contribution_norm(z, weight, neuron)
            self.assertTrue(
                torch.allclose(result[:, neuron] * denominator, explicit, rtol=1e-5, atol=1e-6)
            )

    def test_zero_output_is_finite(self) -> None:
        z = torch.zeros(2, 4)
        weight = torch.randn(3, 4)
        result = compute_cett(z, torch.zeros(2, 3), weight)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(float(result.sum()), 0.0)

    def test_rejects_wrong_orientation(self) -> None:
        with self.assertRaises(ValueError):
            compute_cett(torch.zeros(1, 4), torch.zeros(1, 3), torch.zeros(4, 3))


if __name__ == "__main__":
    unittest.main()
