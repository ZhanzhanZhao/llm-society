"""Compose independent factor files into one run spec."""

from pathlib import Path
import yaml
from experiments.paths import project_root
from agents.components import DEFAULT_GOAL


def _load(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _factor(root, value):
    return dict(value) if isinstance(value, dict) else _load(root / value)


def load_experiment(path):
    root = project_root()
    spec_path = Path(path)
    if not spec_path.is_absolute():
        spec_path = root / spec_path
    raw = _load(spec_path)
    if type(raw.get("max_steps")) is not int:
        raise ValueError("max_steps must be an integer")
    layout = _factor(root, raw["layout"])
    personality = _factor(root, raw["personality"])
    visibility = _factor(root, raw["state_visibility"])
    board = _factor(root, raw["board"])
    model = _factor(root, raw["model"])
    spec = {
        "name": raw["name"],
        "seed": int(raw["seed"]),
        "layout": layout,
        "personality": personality,
        "goal": raw.get("goal", DEFAULT_GOAL),
        "guidance_id": raw["guidance"],
        "state_visibility": visibility,
        "board": board,
        "prompt_version": raw["prompt_version"],
        "flows": list(raw["flows"]),
        "feedback": raw.get("feedback", "log_only"),
        "apply_moves": bool(raw.get("apply_moves", False)),
        "max_steps": int(raw.get("max_steps", 1)),
        "max_agents": raw.get("max_agents"),
        "convergence": raw.get("convergence"),
        "fixed_order": bool(raw.get("fixed_order", False)),
        "show_best_to_model": bool(raw.get("show_best_to_model", False)),
        "context_limits": raw.get("context_limits")
        or {
            "personal_history": 3,
            "migration_history": 4,
            "board_messages": 8,
            "message_chars": 240,
        },
        "stage_max_tokens": raw.get("stage_max_tokens") or {},
        "intent_mode": raw.get("intent_mode", "agent"),
        "sampling": {
            "temperature": model.get("temperature", 0.7),
            "top_p": model.get("top_p", 0.9),
            "max_tokens": model.get("max_tokens", 800),
            "seed": raw.get("sample_seed"),
            "network_attempts": model.get("network_attempts", 3),
            "parse_attempts": model.get("parse_attempts", 3),
            "pause": model.get("pause", 1),
        },
        "model": model,
        "factors": {
            "layout": raw["layout"],
            "personality": raw["personality"],
            "guidance": raw["guidance"],
            "state_visibility": raw["state_visibility"],
            "board": raw["board"],
            "prompt_version": raw["prompt_version"],
            "flows": list(raw["flows"]),
            "feedback": raw.get("feedback", "log_only"),
            "model": raw["model"],
            "show_best_to_model": bool(raw.get("show_best_to_model", False)),
            "intent_mode": raw.get("intent_mode", "agent"),
            "context_limits": raw.get("context_limits") or {},
        },
    }
    allowed = {
        "goal",
        "name",
        "seed",
        "layout",
        "personality",
        "state_visibility",
        "board",
        "model",
        "guidance",
        "prompt_version",
        "flows",
        "feedback",
        "apply_moves",
        "max_steps",
        "max_agents",
        "convergence",
        "fixed_order",
        "context_limits",
        "sample_seed",
        "intent_mode",
        "show_best_to_model",
        "stage_max_tokens",
        "seeds",
        "models",
        "model_assignment",
        "prompt_file",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown experiment settings: {sorted(unknown)}")
    schemas = [
        (
            layout,
            {
                "id",
                "kind",
                "capacity",
                "num_blocks",
                "populations",
                "utility_kind",
                "utility_m",
                "gear",
                "gears",
            },
        ),
        (personality, {"id", "assignment", "text", "big_five", "by_agent"}),
        (board, {"id", "enabled", "scope", "retention", "policy", "limit", "treatment"}),
        (
            model,
            {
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
            },
        ),
    ]
    for value, allowed_keys in schemas:
        if set(value) - allowed_keys:
            raise ValueError(f"Unknown factor settings: {sorted(set(value) - allowed_keys)}")
    for key in ("apply_moves", "fixed_order", "show_best_to_model"):
        if key in raw and type(raw[key]) is not bool:
            raise ValueError(f"{key} must be a YAML boolean")
    if type(board.get("enabled", False)) is not bool:
        raise ValueError("board.enabled must be a boolean")
    if not 0 <= spec["sampling"]["temperature"] <= 2 or not 0 < spec["sampling"]["top_p"] <= 1:
        raise ValueError("Invalid temperature or top_p")
    if type(spec["sampling"]["max_tokens"]) is not int or spec["sampling"]["max_tokens"] < 1:
        raise ValueError("max_tokens must be a positive integer")
    if spec["guidance_id"] != "none" or spec["show_best_to_model"]:
        raise ValueError(
            "Current protocol uses explicit persona text; implicit SVO/best-action guidance is unsupported"
        )
    if spec["stage_max_tokens"]:
        raise ValueError(
            "Current protocol uses model.max_tokens for text and 64 tokens for finite choices"
        )
    if spec["sampling"]["network_attempts"] != 1:
        raise ValueError(
            "Current protocol records one network attempt per stage; resume explicitly after network failure"
        )
    if spec["sampling"]["parse_attempts"] not in (1, 2, 3):
        raise ValueError("parse_attempts must be 1, 2 or 3")
    if spec["flows"] not in (["direct"], ["intent_then_choose"]):
        raise ValueError("Current protocol supports direct or intent_then_choose")
    expected_intent = "off" if spec["flows"] == ["direct"] else "action_bound"
    if spec["intent_mode"] != expected_intent:
        raise ValueError("Current protocol intent_mode must match its decision flow")
    if spec["feedback"] not in ("log_only", "correction"):
        raise ValueError("feedback must be log_only or correction")
    if spec["max_steps"] < 1 or (spec["max_agents"] is not None and spec["max_agents"] < 1):
        raise ValueError("Experiment limits must be positive")
    from experiments.context import DEFAULT_LIMITS

    if set(spec["context_limits"]) - set(DEFAULT_LIMITS):
        raise ValueError("Unknown context limit")
    if any(
        (
            not isinstance(v, int) or isinstance(v, bool) or v < 0
            for v in spec["context_limits"].values()
        )
    ):
        raise ValueError("Context limits must be nonnegative integers")
    if visibility.get("mode") not in ("all", "neighborhood", "own"):
        raise ValueError("Invalid visibility mode")
    fields = visibility.get("fields")
    if (
        fields is None
        or set(fields) != {"density", "self", "others", "collective"}
        or any((type(v) is not bool for v in fields.values()))
    ):
        raise ValueError("Current protocol requires four explicit boolean visibility fields")
    if set(visibility) - {"mode", "fields"}:
        raise ValueError("Unknown visibility setting")
    if layout.get("utility_kind", "paper") not in ("paper", "triangular"):
        raise ValueError("Unknown payoff function")
    if not 0 <= float(layout.get("utility_m", 0.5)) <= 1:
        raise ValueError("utility_m must be in [0, 1]")
    seeds = {key: spec["seed"] for key in ("layout", "assignment", "order", "display", "model")}
    seeds["model"] = raw.get("sample_seed", spec["seed"])
    extra = raw.get("seeds", {})
    if set(extra) - set(seeds):
        raise ValueError("Unknown random source")
    seeds.update(extra)
    spec["seeds"] = seeds
    spec["sampling"]["seed"] = seeds["model"]
    if set(model) & {"api_key", "authorization"}:
        raise ValueError("Credentials must use environment variables, not configuration files")
    from experiments.validation import validate_research

    spec["prompt_file"] = raw.get("prompt_file", "prompts/shared.txt")
    if "models" in raw:
        spec["models"] = {key: _factor(root, value) for (key, value) in raw["models"].items()}
        spec["model_assignment"] = raw.get("model_assignment", {})
    elif "model_assignment" in raw:
        raise ValueError("model_assignment requires models")
    validate_research(spec)
    import copy

    spec["factors"] = {
        key: copy.deepcopy(value)
        for (key, value) in spec.items()
        if key not in ("factors", "sampling", "name")
    }
    return spec
