from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple, Union

# Default local HF path for Qwen3-8B migration experiments.
DEFAULT_MODEL_PATH = "/workspace/data/models/Qwen3-8B"

_THINKING_BLOCK = re.compile(
    r"<think>\s*(.*?)\s*</think>\s*(.*)",
    re.DOTALL | re.IGNORECASE,
)


def split_qwen_thinking(text: str) -> Tuple[str, str, bool]:
    """Split Qwen3 completion into (thinking, answer, truncated)."""
    match = _THINKING_BLOCK.search(text)
    if match is not None:
        return match.group(1).strip(), match.group(2).strip(), False
    if "<think>" in text.lower():
        open_match = re.search(
            r"<think>\s*(.*)",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if open_match is not None:
            return open_match.group(1).strip(), "", True
    return "", text.strip(), False


def apply_chat_template(
    tokenizer,
    messages: List[Dict[str, str]],
    *,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
    tokenize: bool = True,
    return_tensors: Optional[str] = "pt",
    return_dict: bool = True,
    **extra_kwargs: Any,
) -> Union[str, List[int], Dict[str, Any]]:
    """Apply chat template, optionally enabling Qwen3 native thinking."""
    kwargs: Dict[str, Any] = {
        "add_generation_prompt": add_generation_prompt,
        "tokenize": tokenize,
        "return_dict": return_dict,
        **extra_kwargs,
    }
    if return_tensors is not None:
        kwargs["return_tensors"] = return_tensors

    try:
        return tokenizer.apply_chat_template(
            messages,
            enable_thinking=enable_thinking,
            **kwargs,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def apply_chat_template_no_thinking(
    tokenizer,
    messages: List[Dict[str, str]],
    *,
    add_generation_prompt: bool = True,
    tokenize: bool = True,
    return_tensors: Optional[str] = "pt",
    return_dict: bool = True,
    **extra_kwargs: Any,
) -> Union[str, List[int], Dict[str, Any]]:
    """
    Apply chat template with Qwen3 thinking disabled when supported.

    Qwen3 defaults to thinking mode, which breaks JSON-only Schelling prompts.
    Older tokenizers (e.g. Qwen2.5) do not accept enable_thinking and fall back.
    """
    return apply_chat_template(
        tokenizer,
        messages,
        enable_thinking=False,
        add_generation_prompt=add_generation_prompt,
        tokenize=tokenize,
        return_tensors=return_tensors,
        return_dict=return_dict,
        **extra_kwargs,
    )
