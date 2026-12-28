"""Reject unsupported or silently ignored research settings before a model call."""

from experiments.paths import project_root


def validate_research(spec):
    goal = spec.get("goal")
    if not isinstance(goal, str) or not 1 <= len(goal.strip()) <= 1600:
        raise ValueError("goal must contain 1 to 1600 characters")
    if spec.get("prompt_version") != "v6":
        raise ValueError("Only the current v6 protocol is supported")
    if type(spec["max_steps"]) is not int or not 1 <= spec["max_steps"] <= 10:
        raise ValueError("Research runs allow at most 10 rounds")
    if spec["flows"] not in (["direct"], ["intent_then_choose"]):
        raise ValueError("Unsupported research flow")
    if spec.get("feedback") != "log_only":
        raise ValueError("v6 does not implement correction; use log_only")
    root = project_root().resolve()
    prompt = (root / spec.get("prompt_file", "prompts/shared.txt")).resolve()
    if not prompt.is_file() or not prompt.is_relative_to(root / "prompts"):
        raise ValueError("prompt_file must exist under prompts/")
    b = spec["board"]
    if b.get("scope", "global") != "global" or b.get("retention", "epoch") != "epoch":
        raise ValueError("v6 board requires global scope and one-epoch retention")
    if b.get("policy", "mandatory") not in ("mandatory", "voluntary"):
        raise ValueError("Invalid posting policy")
    if b.get("treatment", "original") not in ("original", "truth_at_send", "no_delivery"):
        raise ValueError("Invalid message treatment")
    if b.get("enabled"):
        if not spec.get("apply_moves") or spec.get("max_agents") is not None:
            raise ValueError("Board studies require complete applied rounds")
        if b.get("limit", 12) != spec["context_limits"]["board_messages"]:
            raise ValueError("Board delivery and prompt limits must agree")
        if spec["context_limits"]["message_chars"] < 128:
            raise ValueError("Structured public claims need at least 128 characters")
    allowed_model = {
        "id",
        "model_name",
        "base_url",
        "api_key_env",
        "base_url_env",
        "model_env",
        "default_base_url",
        "default_model",
        "capabilities",
        "temperature",
        "top_p",
        "max_tokens",
        "parse_attempts",
        "network_attempts",
        "pause",
    }
    for m in spec.get("models", {"default": spec["model"]}).values():
        if set(m) - allowed_model:
            raise ValueError("Unknown model profile setting")
        if m.get("network_attempts", 1) != 1:
            raise ValueError("Network failures require explicit resume")
        if m.get("parse_attempts", 2) not in (1, 2, 3):
            raise ValueError("Invalid parse_attempts")
        if not 0 <= m.get("temperature", 0) <= 2 or not 0 < m.get("top_p", 1) <= 1:
            raise ValueError("Invalid model sampling settings")
    if spec.get("model_assignment") and not set(spec["model_assignment"]) <= {
        "by_agent",
        "fractions",
        "seed",
    }:
        raise ValueError("Unknown model assignment setting")
