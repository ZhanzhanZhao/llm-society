"""Last-token interventions on selected post-gating FFN neuron activations."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, Mapping, Sequence

import torch
import torch.nn as nn


class DownProjectionNeuronPatch:
    def __init__(
        self,
        model: nn.Module,
        patches: Mapping[int, tuple[Sequence[int], Sequence[float]]],
        *,
        mode: str,
    ) -> None:
        if mode not in {"replace", "add"}:
            raise ValueError(f"unsupported patch mode: {mode}")
        self.model = model
        self.patches = dict(patches)
        self.mode = mode
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _hook(self, layer: int):
        def hook(module, args):  # noqa: ANN001
            z = args[0]
            indices, values = self.patches[layer]
            index = torch.as_tensor(indices, device=z.device, dtype=torch.long)
            value = torch.as_tensor(values, device=z.device, dtype=z.dtype)
            updated = z.clone()
            if self.mode == "replace":
                updated[:, -1, index] = value
            else:
                updated[:, -1, index] = updated[:, -1, index] + value
            return (updated, *args[1:])

        return hook

    def install(self) -> None:
        self.remove()
        for layer in sorted(self.patches):
            module = self.model.model.layers[layer].mlp.down_proj
            self._handles.append(module.register_forward_pre_hook(self._hook(layer)))

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


@contextmanager
def patch_ffn_neurons(
    model: nn.Module,
    patches: Mapping[int, tuple[Sequence[int], Sequence[float]]],
    *,
    mode: str,
) -> Iterator[DownProjectionNeuronPatch]:
    intervention = DownProjectionNeuronPatch(model, patches, mode=mode)
    try:
        intervention.install()
        yield intervention
    finally:
        intervention.remove()
