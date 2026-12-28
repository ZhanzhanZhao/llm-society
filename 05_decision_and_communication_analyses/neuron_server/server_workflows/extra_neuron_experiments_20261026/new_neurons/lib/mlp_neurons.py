"""Hooks for Qwen3 MLP post-activation neurons z = SiLU(gate)·up (input to down_proj)."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def mlp_neuron_width(model: nn.Module) -> int:
    return int(model.model.layers[0].mlp.intermediate_size)


def n_layers(model: nn.Module) -> int:
    return len(model.model.layers)


class MLPNeuronCapture:
    """Capture (and optionally retain grad on) last-token MLP post-activations."""

    def __init__(
        self,
        model: nn.Module,
        *,
        layers: Optional[Sequence[int]] = None,
        retain_grad: bool = False,
    ) -> None:
        self.model = model
        self.layers = list(layers) if layers is not None else list(range(n_layers(model)))
        self.retain_grad = retain_grad
        self.activations: Dict[int, torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(self, layer_idx: int):
        def hook(module, inputs, output):  # noqa: ANN001
            # inputs[0]: [B, T, intermediate] — retain on full tensor; grads land here.
            z = inputs[0]
            if self.retain_grad and z.requires_grad:
                z.retain_grad()
            self.activations[layer_idx] = z
            return output

        return hook

    def install(self) -> None:
        self.remove()
        for lid in self.layers:
            h = self.model.model.layers[lid].mlp.down_proj.register_forward_hook(
                self._make_hook(lid)
            )
            self._handles.append(h)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def clear(self) -> None:
        self.activations.clear()

    def stack_cpu(self) -> torch.Tensor:
        """Return [n_layers, intermediate] float32 on CPU for layer order self.layers."""
        parts = []
        for lid in self.layers:
            a = self.activations[lid][:, -1, :]
            parts.append(a.detach().float().cpu().reshape(-1))
        return torch.stack(parts, dim=0)

    def grad_stack_cpu(self) -> torch.Tensor:
        parts = []
        for lid in self.layers:
            z = self.activations[lid]
            g = z.grad
            if g is None:
                raise RuntimeError(
                    f"Missing grad for layer {lid} (requires_grad={z.requires_grad})"
                )
            parts.append(g[:, -1, :].detach().float().cpu().reshape(-1))
        return torch.stack(parts, dim=0)


@contextmanager
def capture_mlp_neurons(
    model: nn.Module,
    *,
    layers: Optional[Sequence[int]] = None,
    retain_grad: bool = False,
) -> Iterator[MLPNeuronCapture]:
    cap = MLPNeuronCapture(model, layers=layers, retain_grad=retain_grad)
    try:
        cap.install()
        yield cap
    finally:
        cap.remove()


class MLPNeuronAblation:
    """Zero or set selected (layer, neuron) indices on last-token MLP post-acts."""

    def __init__(
        self,
        model: nn.Module,
        neurons: Sequence[Tuple[int, int]],
        *,
        mode: str = "zero",
        values: Optional[Dict[Tuple[int, int], float]] = None,
    ) -> None:
        self.model = model
        self.neurons = list(neurons)
        self.mode = mode
        self.values = values or {}
        self._by_layer: Dict[int, List[int]] = {}
        for lid, j in self.neurons:
            self._by_layer.setdefault(int(lid), []).append(int(j))
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(self, layer_idx: int, idxs: List[int]):
        mode = self.mode
        values = self.values

        def hook(module, args):  # noqa: ANN001
            z = args[0]
            if not isinstance(z, torch.Tensor):
                return args
            z = z.clone()
            for j in idxs:
                if mode == "zero":
                    z[:, -1, j] = 0
                elif mode == "set":
                    key = (layer_idx, j)
                    z[:, -1, j] = float(values[key])
                else:
                    raise ValueError(mode)
            return (z,) + tuple(args[1:])

        return hook

    def install(self) -> None:
        self.remove()
        for lid, idxs in self._by_layer.items():
            h = self.model.model.layers[lid].mlp.down_proj.register_forward_pre_hook(
                self._make_hook(lid, idxs)
            )
            self._handles.append(h)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "MLPNeuronAblation":
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.remove()


@contextmanager
def patch_mlp_neurons(
    model: nn.Module,
    values: Dict[Tuple[int, int], float],
) -> Iterator[MLPNeuronAblation]:
    """Set last-token MLP neuron activations to provided scalars."""
    neurons = list(values.keys())
    abl = MLPNeuronAblation(model, neurons, mode="set", values=values)
    try:
        abl.install()
        yield abl
    finally:
        abl.remove()
