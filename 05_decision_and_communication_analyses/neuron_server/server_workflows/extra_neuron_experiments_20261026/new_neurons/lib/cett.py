"""Decision-time CETT computation for gated-MLP neurons."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence

import torch
import torch.nn as nn


def compute_cett(
    z: torch.Tensor,
    mlp_output: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    epsilon: float = 1e-8,
    column_norms: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute CETT for decision-position activations.

    Args:
        z: Post-gating activations with shape ``[..., d_ff]``.
        mlp_output: Matching down-projected outputs with shape ``[..., d_model]``.
        down_weight: ``down_proj.weight`` with shape ``[d_model, d_ff]``.
        epsilon: Positive denominator floor.
        column_norms: Optional cached float32 column norms with shape ``[d_ff]``.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if down_weight.ndim != 2:
        raise ValueError(f"down_weight must be rank 2, got {down_weight.shape}")
    if z.shape[:-1] != mlp_output.shape[:-1]:
        raise ValueError("z and mlp_output leading dimensions must match")
    if z.shape[-1] != down_weight.shape[1]:
        raise ValueError("z width does not match down_weight input dimension")
    if mlp_output.shape[-1] != down_weight.shape[0]:
        raise ValueError("mlp_output width does not match down_weight output dimension")

    z32 = z.float()
    out32 = mlp_output.float()
    if column_norms is None:
        norms = down_weight.float().norm(dim=0)
    else:
        norms = column_norms.float()
        if norms.shape != (down_weight.shape[1],):
            raise ValueError("column_norms has the wrong shape")
    denominator = out32.norm(dim=-1, keepdim=True).clamp_min(epsilon)
    return z32.abs() * norms / denominator


def explicit_single_neuron_contribution_norm(
    z: torch.Tensor,
    down_weight: torch.Tensor,
    neuron: int,
) -> torch.Tensor:
    """Reference implementation used by the CETT numeric audit."""
    if not 0 <= neuron < z.shape[-1]:
        raise IndexError(neuron)
    masked = torch.zeros_like(z)
    masked[..., neuron] = z[..., neuron]
    return torch.nn.functional.linear(masked.float(), down_weight.float()).norm(dim=-1)


@dataclass
class LayerDecisionActivation:
    z: torch.Tensor
    mlp_output: torch.Tensor


class CETTActivationCapture:
    """Capture down-projection input and output at the last prompt token."""

    def __init__(self, model: nn.Module, *, layers: Optional[Sequence[int]] = None) -> None:
        self.model = model
        all_layers = list(range(len(model.model.layers)))
        self.layers = list(layers) if layers is not None else all_layers
        invalid = sorted(set(self.layers) - set(all_layers))
        if invalid:
            raise ValueError(f"invalid layer indices: {invalid}")
        self.activations: Dict[int, LayerDecisionActivation] = {}
        self._inputs: Dict[int, torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self.column_norms: Dict[int, torch.Tensor] = {
            lid: model.model.layers[lid].mlp.down_proj.weight.detach().float().norm(dim=0)
            for lid in self.layers
        }

    def _pre_hook(self, layer: int):
        def hook(module, args):  # noqa: ANN001
            z = args[0]
            self._inputs[layer] = z[:, -1, :].detach()

        return hook

    def _post_hook(self, layer: int):
        def hook(module, args, output):  # noqa: ANN001
            self.activations[layer] = LayerDecisionActivation(
                z=self._inputs.pop(layer),
                mlp_output=output[:, -1, :].detach(),
            )

        return hook

    def install(self) -> None:
        self.remove()
        for lid in self.layers:
            module = self.model.model.layers[lid].mlp.down_proj
            self._handles.append(module.register_forward_pre_hook(self._pre_hook(lid)))
            self._handles.append(module.register_forward_hook(self._post_hook(lid)))

    def clear(self) -> None:
        self.activations.clear()
        self._inputs.clear()

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.clear()

    def stacked_cett(self, *, epsilon: float = 1e-8) -> torch.Tensor:
        """Return flattened CETT in ascending requested-layer order on CPU."""
        missing = [lid for lid in self.layers if lid not in self.activations]
        if missing:
            raise RuntimeError(f"missing captured layers: {missing}")
        parts = []
        for lid in self.layers:
            layer = self.activations[lid]
            weight = self.model.model.layers[lid].mlp.down_proj.weight
            value = compute_cett(
                layer.z,
                layer.mlp_output,
                weight,
                epsilon=epsilon,
                column_norms=self.column_norms[lid],
            )
            parts.append(value.detach().cpu())
        return torch.cat(parts, dim=-1)


@contextmanager
def capture_cett_activations(
    model: nn.Module,
    *,
    layers: Optional[Sequence[int]] = None,
) -> Iterator[CETTActivationCapture]:
    capture = CETTActivationCapture(model, layers=layers)
    try:
        capture.install()
        yield capture
    finally:
        capture.remove()
