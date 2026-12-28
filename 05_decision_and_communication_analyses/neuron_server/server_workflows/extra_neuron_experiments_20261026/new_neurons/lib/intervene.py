"""Residual-stream steering / projection removal for Qwen decoder layers."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Literal, Optional, Tuple

import torch
import torch.nn as nn


Mode = Literal["add", "remove"]


class ResidualIntervention:
    """Add α·s·v̂ or remove λ·(h·v̂)v̂ on a decoder-layer output residual.

    If last_token_only=True, only the last sequence position is modified.
    If prefill_only=True, skip decode steps where sequence length is 1
    (KV-cache generation); intervene only on the prompt prefill forward.
    """

    def __init__(
        self,
        *,
        layer_module: nn.Module,
        direction: torch.Tensor,
        mode: Mode = "add",
        strength: float = 0.0,
        scale: float = 1.0,
        last_token_only: bool = True,
        prefill_only: bool = False,
    ) -> None:
        v = direction.detach().float().reshape(-1)
        n = float(torch.linalg.vector_norm(v).item()) + 1e-12
        self.v_unit = (v / n).contiguous()
        self.mode = mode
        self.strength = float(strength)
        self.scale = float(scale)
        self.last_token_only = bool(last_token_only)
        self.prefill_only = bool(prefill_only)
        self._layer = layer_module
        self._handle: Optional[torch.utils.hooks.RemovableHandle] = None

    def _apply(self, h: torch.Tensor) -> torch.Tensor:
        # Decode with KV cache typically has T=1; skip if prefill_only.
        if self.prefill_only and h.dim() >= 2 and h.shape[1] <= 1:
            return h
        v = self.v_unit.to(device=h.device, dtype=h.dtype)
        if self.last_token_only:
            # h: [B, T, D]
            if self.mode == "add":
                h = h.clone()
                h[:, -1, :] = h[:, -1, :] + (self.strength * self.scale) * v
            elif self.mode == "remove":
                h = h.clone()
                last = h[:, -1, :]
                proj = (last * v).sum(dim=-1, keepdim=True)
                h[:, -1, :] = last - self.strength * proj * v
            else:
                raise ValueError(self.mode)
            return h
        if self.mode == "add":
            return h + (self.strength * self.scale) * v
        if self.mode == "remove":
            proj = (h * v).sum(dim=-1, keepdim=True)
            return h - self.strength * proj * v
        raise ValueError(self.mode)

    def _hook(self, module, inputs, output):  # noqa: ANN001
        if self.strength == 0.0 and self.mode == "add":
            return output
        if isinstance(output, tuple):
            h = output[0]
            rest = output[1:]
            h2 = self._apply(h)
            return (h2, *rest)
        return self._apply(output)

    def install(self) -> None:
        if self._handle is not None:
            return
        self._handle = self._layer.register_forward_hook(self._hook)

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "ResidualIntervention":
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.remove()


@contextmanager
def intervene_residual(
    model: nn.Module,
    *,
    layer: int,
    direction: torch.Tensor,
    mode: Mode = "add",
    strength: float = 0.0,
    scale: float = 1.0,
    last_token_only: bool = True,
    prefill_only: bool = False,
) -> Iterator[ResidualIntervention]:
    layers = model.model.layers
    itv = ResidualIntervention(
        layer_module=layers[layer],
        direction=direction,
        mode=mode,
        strength=strength,
        scale=scale,
        last_token_only=last_token_only,
        prefill_only=prefill_only,
    )
    try:
        itv.install()
        yield itv
    finally:
        itv.remove()
