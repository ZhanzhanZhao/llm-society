"""Resolve the actual model once; explicit settings take precedence over env."""

import json
import os

from experiments.paths import project_root
from llm.secrets import load_local_env, require_setting


def build_model(spec):
    root = project_root()
    load_local_env(root / "secrets/local.env")
    cfg = spec["model"]
    capabilities = cfg.get("capabilities", {})
    if isinstance(capabilities, str):
        capabilities = json.loads((root / capabilities).read_text(encoding="utf-8"))
    # Explicit values remove accidental LOCAL_LLM_MODEL overrides between conditions.
    base_url = (
        cfg.get("base_url")
        or os.environ.get(cfg.get("base_url_env", "LOCAL_LLM_BASE_URL"))
        or cfg.get("default_base_url")
    )
    name = (
        cfg.get("model_name")
        or os.environ.get(cfg.get("model_env", "LOCAL_LLM_MODEL"))
        or cfg.get("default_model")
    )
    if not name or not base_url:
        raise ValueError("An explicit model and endpoint are required")
    from llm.local_model import LocalOpenAILanguageModel

    sample = spec["sampling"]
    return LocalOpenAILanguageModel(
        model_name=name,
        base_url=base_url,
        api_key=require_setting(cfg.get("api_key_env", "LOCAL_LLM_API_KEY")),
        capabilities=capabilities,
        temperature=sample["temperature"],
        top_p=sample["top_p"],
        max_tokens=sample["max_tokens"],
        seed=sample.get("seed"),
        parse_attempts=sample["parse_attempts"],
    )
