"""Frozen A1/A2 observational readout monitor (no intervention).

Captures pre-action last-prompt-token activations and scores:
  - A1: signed (optionally z-scored) MLP neuron-set score for K=16/32
  - A2: pooled compliance C = w_C · h_L28
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


DEFAULT_A1_SPEC = Path(
    "/workspace/data/new_neurons/schelling_frozen_transfer/a1_frozen_score_spec.json"
)
DEFAULT_A2_SPEC = Path(
    "/workspace/data/new_neurons/schelling_frozen_transfer/a2_frozen_probe_spec.json"
)


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class FrozenReadoutMonitor:
    """Install capture hooks / score frozen A1 neuron-set and A2 compliance probe."""

    def __init__(
        self,
        model: nn.Module,
        *,
        a1_spec_path: Path | str = DEFAULT_A1_SPEC,
        a2_spec_path: Path | str = DEFAULT_A2_SPEC,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.a1_spec = _load_json(Path(a1_spec_path))
        self.a2_spec = _load_json(Path(a2_spec_path))
        self.eps = float(self.a1_spec.get("eps", 1e-6))

        dir_file = Path(self.a2_spec["direction_file"])
        key = self.a2_spec["direction_key"]
        blob = torch.load(dir_file, map_location="cpu")
        w = blob[key]
        if isinstance(w, torch.Tensor):
            w = w.detach().float().cpu().numpy()
        self.a2_w = np.asarray(w, dtype=np.float64).reshape(-1)
        self.a2_layer = int(self.a2_spec["layer"])
        self.a2_intercept = float(self.a2_spec.get("intercept", 0.0))

        # Optional source norms (may be pending)
        self.norms: Dict[str, Dict[str, float]] = {}
        norms_path = Path(self.a1_spec.get("normalization", {}).get("mu_sigma_file", ""))
        self.norms_ready = False
        if norms_path.is_file():
            raw = _load_json(norms_path)
            # expect {"layer:neuron": {"mu":..., "sigma":...}} or nested
            if "neurons" in raw:
                for n in raw["neurons"]:
                    k = f"{int(n['layer'])}:{int(n['neuron'])}"
                    self.norms[k] = {"mu": float(n["mu"]), "sigma": float(n["sigma"])}
            else:
                for k, v in raw.items():
                    if isinstance(v, dict) and "mu" in v:
                        self.norms[str(k)] = {"mu": float(v["mu"]), "sigma": float(v["sigma"])}
            self.norms_ready = bool(self.norms)

        self.a1_sets: Dict[str, List[Dict[str, Any]]] = {
            k: list(v["neurons"]) for k, v in self.a1_spec["sets"].items()
        }
        self.a1_layers = sorted(
            {
                int(n["layer"])
                for neurons in self.a1_sets.values()
                for n in neurons
            }
        )

        self._handles: List[Any] = []
        self._z_last: Dict[int, torch.Tensor] = {}
        self.enabled = True

    def install(self) -> None:
        self.remove()
        for lid in self.a1_layers:

            def make_hook(layer_id: int):
                def hook(module, inputs, output):  # noqa: ANN001
                    if not self.enabled:
                        return
                    z = inputs[0]
                    # Keep last-token vector only (prefill or decode); caller clears between gens.
                    self._z_last[layer_id] = z[:, -1, :].detach()

                return hook

            h = self.model.model.layers[lid].mlp.down_proj.register_forward_hook(make_hook(lid))
            self._handles.append(h)

    def remove(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def clear(self) -> None:
        self._z_last.clear()

    def _a1_score(self, k: str) -> Tuple[float, Dict[str, float]]:
        neurons = self.a1_sets[k]
        parts: List[float] = []
        per: Dict[str, float] = {}
        for n in neurons:
            lid = int(n["layer"])
            nid = int(n["neuron"])
            sign = float(n.get("sign", 1.0))
            z_t = self._z_last.get(lid)
            if z_t is None:
                val = 0.0
            else:
                val = float(z_t.reshape(-1)[nid].float().cpu())
            key = f"{lid}:{nid}"
            if self.norms_ready and key in self.norms:
                mu = self.norms[key]["mu"]
                sigma = self.norms[key]["sigma"]
                z = (val - mu) / (sigma + self.eps)
            else:
                z = val
            scored = sign * z
            parts.append(scored)
            per[key] = scored
        return float(np.sum(parts)), per

    @torch.no_grad()
    def score_prefill(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Forward prompt once; return frozen scores at last prompt token."""
        self.clear()
        self.enabled = True
        kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "output_hidden_states": True,
            "use_cache": False,
        }
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        out = self.model(**kwargs)
        # residual after layer L: hidden_states[L+1]
        hs = out.hidden_states
        last = input_ids.shape[-1] - 1
        h = hs[self.a2_layer + 1][0, last, :].detach().float().cpu().numpy().astype(np.float64)
        c = float(np.dot(self.a2_w, h) + self.a2_intercept)

        a1_k16, _ = self._a1_score("16")
        a1_k32, a1_detail = self._a1_score("32")

        return {
            "A2_compliance_score": c,
            "A2_layer": self.a2_layer,
            "A1_K16_score": a1_k16,
            "A1_K32_score": a1_k32,
            "A1_norms_applied": bool(self.norms_ready),
            "prompt_n_tokens": int(input_ids.shape[-1]),
            # compact detail for smoke debugging (K32 only)
            "A1_K32_per_neuron": {k: float(v) for k, v in list(a1_detail.items())[:8]},
        }
