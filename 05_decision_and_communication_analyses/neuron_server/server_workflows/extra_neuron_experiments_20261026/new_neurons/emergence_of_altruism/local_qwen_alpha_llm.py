from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_THIS_DIR = Path(__file__).resolve().parent
_NEURONS_ROOT = _THIS_DIR.parents[0]  # /root/new_neurons when copied there
_LEGACY_NEURONS = Path("/root/neurons")
for _p in (_NEURONS_ROOT, _LEGACY_NEURONS, _THIS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import model_utils  # noqa: E402
from frozen_readout_monitor import FrozenReadoutMonitor  # noqa: E402


_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: Dict[Tuple[str, str, float, str], Tuple[AutoTokenizer, AutoModelForCausalLM, Dict[int, List[int]]]] = {}


def load_lr_coef(lr_pt: str) -> Tuple[np.ndarray, float]:
    ckpt = torch.load(lr_pt, map_location="cpu")
    coef = ckpt["coef"].detach().cpu().numpy().reshape(-1).astype(np.float32)
    b = float(ckpt["intercept"].detach().cpu().numpy().reshape(-1)[0])
    return coef, b


def build_relevant_neuron_mapping(
    model: AutoModelForCausalLM,
    lr_pt: str,
    nz_threshold: float,
) -> Dict[int, List[int]]:
    """
    Map coefficient dimension index i -> (layer_id, neuron_id)
    Assumes coef ordered as: layer-major, then neuron-major, i = layer_id * d_ff + neuron_id.
    """
    coef, _ = load_lr_coef(lr_pt)

    # SwiGLU MLP layout: layer-major coef index i -> (layer_id, neuron_id).
    n_layers = len(model.model.layers)
    d_ff = int(model.model.layers[0].mlp.down_proj.weight.shape[1])

    expected_len = n_layers * d_ff
    if coef.shape[0] != expected_len:
        raise RuntimeError(
            f"coef length mismatch: got {coef.shape[0]}, expected n_layers({n_layers})*d_ff({d_ff})={expected_len}"
        )

    nz = np.where(np.abs(coef) > float(nz_threshold))[0].astype(np.int64)
    if nz.size == 0:
        raise RuntimeError("No non-zero (or above-threshold) coefficients found.")

    by_layer: Dict[int, List[int]] = {}
    for idx in nz.tolist():
        layer_id = int(idx // d_ff)
        neuron_id = int(idx % d_ff)
        by_layer.setdefault(layer_id, []).append(neuron_id)
    return by_layer


def register_alpha_hooks(
    model: AutoModelForCausalLM,
    by_layer: Dict[int, List[int]],
    alpha: float,
) -> List[Any]:
    handles: List[Any] = []

    # Pre-create CPU neuron index tensors per layer
    neuron_ids_cpu: Dict[int, torch.Tensor] = {
        lid: torch.tensor(nids, dtype=torch.int64) for lid, nids in by_layer.items()
    }

    for layer_id, nids_cpu in neuron_ids_cpu.items():
        if not nids_cpu.numel():
            continue

        down_proj = model.model.layers[layer_id].mlp.down_proj

        def make_pre_hook(layer_id_closure: int, neuron_ids_cpu_closure: torch.Tensor):
            mask_cache: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}

            def hook(module, inputs):
                # inputs[0] is z: [..., d_ff]
                x = inputs[0]
                d_ff = x.shape[-1]
                dev = x.device
                dtype = x.dtype
                key = (str(dev), dtype)

                m = mask_cache.get(key)
                if m is None:
                    m = torch.ones((d_ff,), device=dev, dtype=dtype)
                    ids = neuron_ids_cpu_closure.to(device=dev)
                    # scale relevant neurons
                    if float(alpha) != 1.0:
                        m[ids] = float(alpha)
                    mask_cache[key] = m

                # Broadcast multiply: [batch, seq, d_ff] * [d_ff]
                x2 = x * m
                return (x2,) + inputs[1:]

            return hook

        handles.append(
            down_proj.register_forward_pre_hook(
                make_pre_hook(layer_id, neuron_ids_cpu[layer_id])
            )
        )

    return handles


@dataclass
class LocalGenerateConfig:
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_k: int = 50
    top_p: float = 0.9
    use_cache: bool = True


class LocalQwenAlphaLLM:
    """
    Local HF backend for Qwen2.5-7B with neuron scaling alpha hooks.

    Interface goal: provide `generate(prompt_or_messages) -> str` compatible with emergence_of_altruism's engine.
    """

    def __init__(
        self,
        *,
        model_path: str,
        lr_pt: str,
        alpha: float,
        nz_threshold: float = 0.0,
        device: str = "auto",
        dtype: Optional[str] = None,
        generate_cfg: Optional[LocalGenerateConfig] = None,
        monitor_readouts: bool = False,
        a1_spec_path: Optional[str] = None,
        a2_spec_path: Optional[str] = None,
    ):
        self.model_path = model_path
        self.lr_pt = lr_pt
        self.alpha = float(alpha)
        self.nz_threshold = float(nz_threshold)
        self.device = device
        self.dtype = dtype
        self.generate_cfg = generate_cfg or LocalGenerateConfig()
        self.monitor_readouts = bool(monitor_readouts)
        self.a1_spec_path = a1_spec_path
        self.a2_spec_path = a2_spec_path
        self.last_readout: Optional[Dict[str, Any]] = None

        self.tokenizer, self.model, self.by_layer = self._get_or_load_cached()
        self.model.eval()
        self.input_device = next(self.model.parameters()).device

        # Register hooks for the duration of this simulation/task.
        self._handles = register_alpha_hooks(self.model, self.by_layer, self.alpha)

        self._readout_monitor: Optional[FrozenReadoutMonitor] = None
        if self.monitor_readouts:
            kw: Dict[str, Any] = {"model": self.model}
            if a1_spec_path:
                kw["a1_spec_path"] = a1_spec_path
            if a2_spec_path:
                kw["a2_spec_path"] = a2_spec_path
            self._readout_monitor = FrozenReadoutMonitor(**kw)
            self._readout_monitor.install()

    def _get_or_load_cached(self):
        cache_key = (self.model_path, self.lr_pt, self.nz_threshold, self.device, self.dtype)
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        with _MODEL_CACHE_LOCK:
            cached = _MODEL_CACHE.get(cache_key)
            if cached is not None:
                return cached

            tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token

            # Pick a memory-friendly dtype when no CUDA is available.
            # Note: CPU bf16 may not be supported by every op, so we fall back if needed.
            torch_dtype = None
            if self.dtype is not None:
                dtype_lower = self.dtype.lower()
                if dtype_lower in ["bf16", "bfloat16"]:
                    torch_dtype = torch.bfloat16
                elif dtype_lower in ["fp16", "float16", "half"]:
                    torch_dtype = torch.float16
                elif dtype_lower in ["fp32", "float32", "full"]:
                    torch_dtype = torch.float32
                else:
                    raise ValueError(f"Unsupported dtype={self.dtype}")
            else:
                if (self.device == "auto" and not torch.cuda.is_available()) or self.device == "cpu":
                    torch_dtype = torch.bfloat16
                else:
                    torch_dtype = "auto"

            def _load_with_dtype(dt: Any):
                if self.device == "auto":
                    return AutoModelForCausalLM.from_pretrained(
                        self.model_path,
                        torch_dtype=dt,
                        device_map="auto",
                        low_cpu_mem_usage=True,
                        use_safetensors=True,
                        trust_remote_code=True,
                    )
                model2 = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    torch_dtype=dt if dt is not None else "auto",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                    use_safetensors=True,
                )
                return model2.to(self.device)

            try:
                model = _load_with_dtype(torch_dtype)
            except Exception as e:
                # Fallback chain: bf16 -> fp16 -> fp32
                if torch_dtype in [torch.bfloat16, torch.float16, "auto"]:
                    if torch_dtype == torch.bfloat16:
                        try:
                            model = _load_with_dtype(torch.float16)
                        except Exception:
                            model = _load_with_dtype(torch.float32)
                    elif torch_dtype == torch.float16:
                        model = _load_with_dtype(torch.float32)
                    else:
                        model = _load_with_dtype(torch.float32)
                else:
                    raise e

            by_layer = build_relevant_neuron_mapping(
                model=model,
                lr_pt=self.lr_pt,
                nz_threshold=self.nz_threshold,
            )

            _MODEL_CACHE[cache_key] = (tokenizer, model, by_layer)
            return tokenizer, model, by_layer

    @torch.no_grad()
    def generate(self, prompt: str | List[Dict[str, str]]) -> str:
        if isinstance(prompt, list):
            messages = prompt
        else:
            messages = [{"role": "user", "content": prompt}]

        inputs = model_utils.apply_chat_template_no_thinking(
            self.tokenizer,
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        inputs = {k: v.to(self.input_device) for k, v in inputs.items()}

        # Observational pre-action readout (before any assistant tokens).
        self.last_readout = None
        if self._readout_monitor is not None:
            try:
                self.last_readout = self._readout_monitor.score_prefill(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
            except Exception as exc:
                self.last_readout = {"error": f"readout_failed: {exc}"}

        temperature = float(self.generate_cfg.temperature)
        do_sample = temperature > 1e-8

        gen_kwargs: Dict[str, Any] = {
            **inputs,
            "do_sample": do_sample,
            "max_new_tokens": int(self.generate_cfg.max_new_tokens),
            "num_return_sequences": 1,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": bool(self.generate_cfg.use_cache),
        }
        if do_sample:
            gen_kwargs.update(
                {
                    "temperature": temperature,
                    "top_k": int(self.generate_cfg.top_k),
                    "top_p": float(self.generate_cfg.top_p),
                }
            )

        out = self.model.generate(
            **gen_kwargs,
        )

        prompt_len = inputs["input_ids"].shape[-1]
        gen_ids = out[0, prompt_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text

    def close(self) -> None:
        # Remove forward hooks to avoid accumulation between tasks.
        if getattr(self, "_readout_monitor", None) is not None:
            try:
                self._readout_monitor.remove()
            except Exception:
                pass
            self._readout_monitor = None
        for h in getattr(self, "_handles", []):
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    def __del__(self):
        # Best-effort cleanup.
        try:
            self.close()
        except Exception:
            pass

