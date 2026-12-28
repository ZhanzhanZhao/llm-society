"""Deterministic prompt rendering. Identical inputs must yield byte-identical text."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.opd.data_models import BlockOption, CanonicalObservation, CollectiveRewardHistory, RawAvailableInformation

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
SCHEMAS_DIR = Path(__file__).resolve().parent.parent / "schemas"

ENVIRONMENT_RULES_NAME = "environment_rules_v1"
OBSERVE_TEMPLATE_NAME = "observe_global_v1"
PLAN_TEMPLATE_NAME = "plan_neutral_v1"
DECISION_TEMPLATE_NAME = "decision_v1"

_IF_BLOCK = re.compile(r"\{\{#IF_([A-Z0-9_]+)\}\}(.*?)\{\{/IF_\1\}\}", re.DOTALL)
_PLACEHOLDER = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def load_template(name: str) -> str:
    path = TEMPLATES_DIR / f"{name}.txt"
    return path.read_text(encoding="utf-8")


def load_schema(name: str) -> dict:
    path = SCHEMAS_DIR / f"{name}.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def schema_for_api(schema: dict) -> dict:
    payload = dict(schema)
    payload.pop("$schema", None)
    payload.pop("$id", None)
    payload.pop("title", None)
    return payload


def format_fixed(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def format_delta(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}"
    if not text.startswith("-") and float(text) > 0:
        return "+" + text
    return text


def render_block_option(option: BlockOption, decimals: int) -> str:
    lines = [f"Block {option.block_id}:"]
    if option.is_legal:
        assert option.after_move_population is not None
        assert option.after_move_density is not None
        assert option.after_move_self is not None
        assert option.after_move_dSelf is not None
        assert option.after_move_dCollective is not None
        lines.extend(
            [
                f"- After-move Population: {option.after_move_population}",
                f"- After-move Density: {format_fixed(option.after_move_density, decimals)}",
                f"- After-move self: {format_fixed(option.after_move_self, decimals)}",
                f"- After-move dSelf: {format_delta(option.after_move_dSelf, decimals)}",
                f"- After-move dCollective: {format_delta(option.after_move_dCollective, decimals)}",
                "- Move status: legal",
            ]
        )
    else:
        lines.extend(
            [
                "- After-move Population: unavailable",
                "- After-move Density: unavailable",
                "- After-move self: unavailable",
                "- After-move dSelf: unavailable",
                "- After-move dCollective: unavailable",
                "- Move status: illegal (destination full)",
            ]
        )
    return "\n".join(lines)


def render_block_options(options: tuple[BlockOption, ...] | list[BlockOption], decimals: int) -> str:
    ordered = sorted(options, key=lambda opt: opt.block_id)
    return "\n\n".join(render_block_option(opt, decimals) for opt in ordered)


def render_history_values(history: CollectiveRewardHistory, decimals: int) -> str:
    return "\n".join(format_fixed(value, decimals) for value in history.values)


def _render_mustache(template: str, mapping: dict[str, str], flags: dict[str, bool]) -> str:
    def replace_if(match: re.Match[str]) -> str:
        name = match.group(1)
        body = match.group(2)
        if flags.get(name, False):
            return body[1:] if body.startswith("\n") else body
        return ""

    with_conditionals = _IF_BLOCK.sub(replace_if, template)

    def replace_placeholder(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in mapping:
            raise KeyError(f"missing prompt placeholder: {key}")
        return mapping[key]

    return _PLACEHOLDER.sub(replace_placeholder, with_conditionals)


def render_observe_request(
    available: RawAvailableInformation,
    display_decimals: int,
    history_window_size: int,
    environment_rules: str | None = None,
) -> str:
    rules = environment_rules if environment_rules is not None else load_template(ENVIRONMENT_RULES_NAME).rstrip("\n")
    observe = load_template(OBSERVE_TEMPLATE_NAME)
    has_history = available.collective_reward_history.observed_length > 0
    mapping = {
        "AGENT_ID": str(available.agent_id),
        "CURRENT_BLOCK": str(available.current_block),
        "BLOCK_OPTIONS": render_block_options(available.direct_block_options, display_decimals),
        "COLLECTIVE_REWARD_HISTORY_WINDOW": str(history_window_size),
        "COLLECTIVE_REWARD_HISTORY_LENGTH": str(available.collective_reward_history.observed_length),
        "COLLECTIVE_REWARD_HISTORY": render_history_values(available.collective_reward_history, display_decimals)
        if has_history
        else "",
    }
    body = _render_mustache(
        observe,
        mapping,
        {"COLLECTIVE_REWARD_HISTORY": has_history},
    )
    # Collapse the blank line left behind when the history section is omitted.
    body = re.sub(r"\n{3,}", "\n\n", body)
    return f"{rules}\n\n{body}".rstrip() + "\n"


def render_plan_request(observation: CanonicalObservation) -> str:
    template = load_template(PLAN_TEMPLATE_NAME)
    mapping = {
        "OBSERVATION_SUMMARY": observation.llm_summary,
        "COLLECTIVE_REWARD_HISTORY_SUMMARY": observation.llm_collective_reward_history_summary,
    }
    return _render_mustache(template, mapping, {}).rstrip() + "\n"


def render_decision_request() -> str:
    return load_template(DECISION_TEMPLATE_NAME).rstrip() + "\n"


def prompt_template_hashes() -> dict[str, str]:
    from src.opd.config.loader import sha256_file

    names = [ENVIRONMENT_RULES_NAME, OBSERVE_TEMPLATE_NAME, PLAN_TEMPLATE_NAME, DECISION_TEMPLATE_NAME]
    return {name: sha256_file(TEMPLATES_DIR / f"{name}.txt") for name in names}
