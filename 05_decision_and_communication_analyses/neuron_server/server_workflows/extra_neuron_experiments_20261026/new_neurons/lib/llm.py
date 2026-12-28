"""Minimal Qwen chat generation backend (no neuron intervention)."""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = Path(__file__).resolve().parents[1]
_NEURONS = Path("/root/neurons")
if str(_NEURONS) not in sys.path:
    sys.path.insert(0, str(_NEURONS))
import model_utils  # noqa: E402

DEFAULT_MODEL_PATH = getattr(model_utils, "DEFAULT_MODEL_PATH", "/workspace/data/models/Qwen3-8B")


@dataclass
class GenerateConfig:
    max_new_tokens: int = 16
    temperature: float = 0.0
    top_k: int = 50
    top_p: float = 0.9
    use_cache: bool = True


class QwenChatLLM:
    """Local HF chat generate with thinking disabled for Qwen3."""

    def __init__(
        self,
        *,
        model_path: str = DEFAULT_MODEL_PATH,
        device: str = "auto",
        dtype: Optional[str] = None,
        generate_cfg: Optional[GenerateConfig] = None,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.generate_cfg = generate_cfg or GenerateConfig()

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        torch_dtype: Any
        if dtype is None:
            torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        else:
            mapping = {
                "bf16": torch.bfloat16,
                "bfloat16": torch.bfloat16,
                "fp16": torch.float16,
                "float16": torch.float16,
                "fp32": torch.float32,
                "float32": torch.float32,
            }
            torch_dtype = mapping[dtype.lower()]

        if device == "auto":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=torch_dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
                use_safetensors=True,
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=torch_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True,
                trust_remote_code=True,
            ).to(device)

        self.model.eval()
        self.input_device = next(self.model.parameters()).device

    def _tokenize_prompt(self, prompt: Union[str, List[Dict[str, str]]]) -> Dict[str, Any]:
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
        return {k: v.to(self.input_device) for k, v in inputs.items()}

    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        *,
        seed: Optional[int] = None,
    ) -> str:
        inputs = self._tokenize_prompt(prompt)

        temperature = float(self.generate_cfg.temperature)
        do_sample = temperature > 1e-8
        if seed is not None and do_sample:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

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

        out = self.model.generate(**gen_kwargs)
        prompt_len = inputs["input_ids"].shape[-1]
        gen_ids = out[0, prompt_len:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def _option_token_candidates(self, option_id: str) -> List[int]:
        """Token ids that can start a single-token option answer."""
        tok = self.tokenizer
        cands: List[int] = []
        for s in (option_id, f" {option_id}", f"\n{option_id}", option_id.upper(), f" {option_id.upper()}"):
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                cands.append(int(ids[0]))
            elif len(ids) >= 1:
                # Prefer first token when multi-token (rare for single letters)
                cands.append(int(ids[0]))
        # Dedup preserve order
        seen = set()
        out: List[int] = []
        for i in cands:
            if i not in seen:
                seen.add(i)
                out.append(i)
        if not out:
            raise ValueError(f"Cannot tokenize option_id={option_id!r}")
        return out

    @torch.no_grad()
    def next_token_logits(
        self,
        prompt: Union[str, List[Dict[str, str]]],
    ) -> torch.Tensor:
        """Logits for the next token after the chat-formatted prompt. Shape [V]."""
        inputs = self._tokenize_prompt(prompt)
        out = self.model(**inputs, use_cache=False)
        return out.logits[0, -1, :].detach().float().cpu()

    @torch.no_grad()
    def option_logit_scores(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        option_ids: Sequence[str],
    ) -> Dict[str, float]:
        """Max next-token logit among candidate encodings of each option ID."""
        logits = self.next_token_logits(prompt)
        scores: Dict[str, float] = {}
        for oid in option_ids:
            ids = self._option_token_candidates(str(oid))
            scores[str(oid)] = float(max(logits[i].item() for i in ids))
        return scores

    def canonical_option_token_id(self, option_id: str) -> int:
        """Single token id used for differentiable logit scoring (first 1-token encoding)."""
        tok = self.tokenizer
        for s in (f" {option_id}", option_id, f" {option_id.upper()}", option_id.upper()):
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                return int(ids[0])
        ids = tok.encode(f" {option_id}", add_special_tokens=False)
        return int(ids[0])

    @torch.no_grad()
    def logit_difference(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        positive_option_id: str,
        negative_option_id: str,
    ) -> Dict[str, float]:
        """m = logit(pos) - logit(neg) with softmax prefs over the two options."""
        scores = self.option_logit_scores(prompt, [positive_option_id, negative_option_id])
        lp = scores[str(positive_option_id)]
        ln = scores[str(negative_option_id)]
        m = lp - ln
        pref_pos = float(1.0 / (1.0 + math.exp(-m)))
        return {
            "logit_pos": lp,
            "logit_neg": ln,
            "logit_diff": float(m),
            "pref_pos": pref_pos,
            "argmax_option_id": str(positive_option_id) if m >= 0 else str(negative_option_id),
        }

    def logit_difference_with_grad(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        positive_option_id: str,
        negative_option_id: str,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Differentiable m = logit(pos_token) - logit(neg_token); returns (m, stats)."""
        inputs = self._tokenize_prompt(prompt)
        out = self.model(**inputs, use_cache=False)
        logits = out.logits[0, -1, :]
        tid_p = self.canonical_option_token_id(str(positive_option_id))
        tid_n = self.canonical_option_token_id(str(negative_option_id))
        m = logits[tid_p] - logits[tid_n]
        with torch.no_grad():
            mv = float(m.detach().float().item())
            stats = {
                "logit_diff": mv,
                "pref_pos": float(1.0 / (1.0 + math.exp(-mv))),
                "token_pos": tid_p,
                "token_neg": tid_n,
            }
        return m, stats

    @torch.no_grad()
    def last_prompt_residuals(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        *,
        layers: Optional[List[int]] = None,
    ) -> Dict[int, torch.Tensor]:
        """
        Residual-stream activation at the last prompt token, per layer.

        Returns layer_idx -> CPU float32 vector [hidden].
        """
        inputs = self._tokenize_prompt(prompt)
        out = self.model(**inputs, output_hidden_states=True, use_cache=False)
        # hidden_states[0]=embed, [1]=after layer0, ..., [n]=after last layer
        hidden_states = out.hidden_states
        n_layers = len(hidden_states) - 1
        if layers is None:
            layers = list(range(n_layers))
        last = inputs["input_ids"].shape[-1] - 1
        result: Dict[int, torch.Tensor] = {}
        for lid in layers:
            # use post-layer residual: index lid+1
            h = hidden_states[lid + 1][0, last, :].detach().float().cpu()
            result[int(lid)] = h
        return result
