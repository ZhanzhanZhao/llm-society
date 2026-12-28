"""Program-owned perception, action-bound stated intent, fresh choice ordering.

All public facts are constructed ONLY from the masked observation. Labels below
are program facts, never model-readout accuracy. Intent is an unverified report.
"""

import copy
import json
import random
import re
import numpy as np
from concordia.document import interactive_document
from concordia.language_model import language_model
from experiments.context import clip_board, clip_lines, clip_memory, limits_of
from experiments.randomness import derived_seed
from experiments.paths import project_root
from llm.errors import ModelCallError
from agents.components import DEFAULT_GOAL

INTENTS = ("self", "others", "collective", "stability", "explore", "mixed", "unspecified")
DONE = {
    "chosen",
    "pending_execution",
    "executed_move",
    "executed_stay",
    "rejected_illegal",
    "counterfactual",
}


def numeric(x):
    return isinstance(x, (int, float)) and (not isinstance(x, bool))


def direction(x):
    if not numeric(x):
        return "unknown"
    return "gain" if x > 1e-09 else "loss" if x < -1e-09 else "unchanged"


def number(x):
    if not numeric(x):
        return "unknown"
    if abs(x) < 1e-09:
        return "0"
    return f"{x:.6g}"


def visible_facts(packet, move):
    """No city truth, no inferred hidden payoff, no unsolicited best-action hint."""
    card = packet["option_cards"][str(move)]
    stay = packet["option_cards"][str(packet["origin"])]
    before = stay.get("density", "unknown")
    after = card.get("density", "unknown")
    density_delta = (
        after - before
        if numeric(before) and numeric(after) and (card.get("legal") is True)
        else "unknown"
    )
    return dict(
        source="program_from_visible_observation",
        target=str(move),
        origin=str(packet["origin"]),
        legal=card.get("legal", "unknown"),
        density_before=before,
        density_after=after,
        density_delta=density_delta,
        density_direction={
            "gain": "higher",
            "loss": "lower",
            "unchanged": "equal",
            "unknown": "unknown",
        }[direction(density_delta)],
        personal_payoff_before=stay.get("self_reward", "unknown"),
        personal_payoff_after=card.get("self_reward", "unknown"),
        **{
            key: card.get(key, "unknown")
            for key in (
                "d_self",
                "d_others",
                "d_collective",
                "self_direction",
                "others_direction",
                "collective_direction",
            )
        },
    )


def fact_line(facts):
    parts = [
        f"Block {facts['target']} ({('stay' if facts['target'] == facts['origin'] else 'move')}), legal={facts['legal']}"
    ]
    if facts["legal"] is False:
        return "; ".join(parts) + "; unavailable"
    parts.append(
        "residential density "
        + number(facts["density_before"])
        + " -> "
        + number(facts["density_after"])
        + " ("
        + facts["density_direction"]
        + ")"
    )
    parts.append(
        "your payoff "
        + number(facts["personal_payoff_before"])
        + " -> "
        + number(facts["personal_payoff_after"])
    )
    for label, key in [("self", "self"), ("others", "others"), ("total", "collective")]:
        parts.append(
            "delta "
            + label
            + "="
            + number(facts["d_" + key])
            + " ("
            + facts[key + "_direction"]
            + ")"
        )
    return "; ".join(parts)


def display_order(packet, stage, attempt=0):
    ids = sorted(packet["option_cards"], key=int)
    rng = random.Random(
        derived_seed(
            packet.get("display_seed", 0), packet.get("step", 0), packet["agent_id"], stage, attempt
        )
    )
    rng.shuffle(ids)
    return ids


def context_text(packet, order, memory_text="", personality_text=None, goal_text=None):
    limits = limits_of(packet)
    (memory, _) = clip_memory(memory_text, limits["personal_history"])
    (history, _) = clip_lines(packet.get("migration_history_all", []), limits["migration_history"])
    (board, _, _) = clip_board(
        packet.get("board_messages", []), limits["board_messages"], limits["message_chars"]
    )
    template = (project_root() / packet.get("prompt_file", "prompts/shared.txt")).read_text(
        encoding="utf-8"
    )
    return template.format(
        goal=packet.get("goal", DEFAULT_GOAL) if goal_text is None else goal_text,
        agent_id=packet["agent_id"],
        origin=packet["origin"],
        personality=packet.get("personality", "") if personality_text is None else personality_text,
        table="\n".join((fact_line(visible_facts(packet, b)) for b in order)),
        memory=memory or "(none)",
        history="\n".join(history) or "(none)",
        board="\n".join(
            (f"post {p.get('message_id', '')} round {p['step']}: {p['content']}" for p in board)
        )
        or "(none)",
        own_communication=json.dumps(packet.get("own_communication"), ensure_ascii=False)
        if packet.get("own_communication")
        else "(none)",
    )


def parse_proposal(text, options, include_move=True):
    obj = json.loads(text)
    keys = {"intent", "reason", "move"} if include_move else {"intent", "reason"}
    if not isinstance(obj, dict) or set(obj) != keys:
        raise ValueError("Required JSON keys: " + ", ".join(sorted(keys)))
    if include_move:
        raw_move = str(obj["move"]).strip()
        match = re.fullmatch("(?:Block\\s+)?(\\d+)", raw_move, re.IGNORECASE)
        normalized = match.group(1) if match else raw_move
        if isinstance(obj["move"], bool) or normalized not in options:
            raise ValueError("move must be an available block ID")
        obj["move"] = normalized
    if obj["intent"] not in INTENTS:
        raise ValueError("intent must be one allowed category")
    if not isinstance(obj["reason"], str) or not 1 <= len(obj["reason"].strip()) <= 1200:
        raise ValueError("reason must be a nonempty explanation of at most 1200 characters")
    obj["reason"] = obj["reason"].strip()
    return obj


def decide(
    model,
    packet,
    record,
    store,
    *,
    memory_text="",
    personality_text=None,
    goal_text=None,
    temperature=0,
    top_p=1,
    max_tokens=240,
    seed=None,
    parse_attempts=2,
):
    from experiments.flows import DecisionHalt

    if record.get("status") in DONE:
        return record
    stages = record.setdefault("stages", {})
    record.setdefault(
        "program_facts", {b: visible_facts(packet, b) for b in packet["option_cards"]}
    )
    record["perception_source"] = "program"
    record["model_readout_measured"] = False
    menus = record.setdefault("stage_menus", {})

    def stage(name, question, extra="", finite=False, include_move=True):
        if name in stages:
            return stages[name]
        error = None
        failure = None
        attempts = 1 if finite else parse_attempts
        for attempt in range(attempts):
            order = display_order(packet, name, attempt)
            options = [b for b in order if packet["option_cards"][b].get("legal") is not False]
            menus.setdefault(name, []).append(
                dict(
                    attempt=attempt + 1,
                    table_order=order,
                    action_options=options,
                    letter_to_block={chr(97 + i): b for (i, b) in enumerate(options)}
                    if finite
                    else None,
                )
            )
            body = context_text(packet, order, memory_text, personality_text, goal_text) + extra
            document = interactive_document.InteractiveDocument(
                model,
                rng=np.random.default_rng(derived_seed(seed, record["action_id"], name, attempt)),
            )
            document.statement(body)
            if error:
                document.statement(
                    "Previous format error: " + error + ". Follow the complete JSON format below."
                )
            before = len(model.calls)
            value = None
            failure = None
            if hasattr(model, "_seed"):
                model._seed = derived_seed(seed, record["action_id"], name, attempt)
            try:
                if finite:
                    index = document.multiple_choice_question(
                        question, options, randomize_choices=False
                    )
                    value = options[index]
                else:
                    raw = document.open_question(
                        question,
                        max_tokens=max_tokens,
                        terminators=(),
                        temperature=temperature,
                        top_p=top_p,
                    )
                    if model.calls[-1].get("finish_reason") == "length":
                        raise ValueError("Truncated response")
                    value = parse_proposal(raw.strip(), options, include_move)
            except ModelCallError as exc:
                failure = "network_failure"
                error = str(exc)
            except (ValueError, language_model.InvalidResponseError) as exc:
                failure = "format_failure"
                error = str(exc)
            finally:
                calls = copy.deepcopy(model.calls[before:])
                for call in calls:
                    call["stage"] = name
                    call["stage_attempt"] = attempt + 1
                    if not finite:
                        call["parsed"] = failure is None
                    call["display_order"] = list(order)
                    call["action_options"] = list(options)
                record["calls"].extend(calls)
                record["prompts"].extend((c["prompt"] for c in calls if "prompt" in c))
                store.save_action(record)
            if failure is None:
                stages[name] = value
                store.save_action(record)
                return value
            record["format_errors"].append(
                dict(stage=name, attempt=attempt + 1, kind=failure, error=error)
            )
            if failure == "network_failure":
                break
        record["status"] = failure
        record["failure_kind"] = "network" if failure == "network_failure" else "format"
        store.save_action(record)
        raise DecisionHalt(record)

    intent_text = "Intent labels describe your stated priority, not a factual payoff classification: self = personal payoff; others = other residents payoff; collective = total payoff; stability = avoid disruption; explore = learn about unknown options; mixed = several priorities; unspecified = no clear priority. All are acceptable."
    proposal_question = (
        "Propose one available block ID, written as the number only. Give a short reason (at most two sentences) explaining WHY you prefer this action and the tradeoff or uncertainty you accept, rather than copying its numbers. Use only shown facts. "
        + "The reason must refer to the SAME block ID as move. Staying means choosing your current block. "
        + intent_text
        + ' Return only this complete JSON with the empty strings filled: {"move":"","intent":"","reason":""}'
    )
    if record["flow"] == "direct":
        move = stage(
            "direct", "Which block do you choose? The current block means staying.", finite=True
        )
        record.update(reason=None, reason_timing=None, reason_for_move=None, intent=None)
    elif record["flow"] == "intent_then_choose":
        proposal = stage("proposal", proposal_question)
        candidate = proposal["move"]
        record["proposal"] = dict(proposal, source="model", timing="before_final_choice")
        record["candidate"] = {"move": candidate, "source": "model"}
        record["candidate_facts"] = visible_facts(packet, candidate)
        extra = (
            "\nYour proposal: "
            + json.dumps(proposal)
            + "\nProgram facts for that proposed action: "
            + fact_line(record["candidate_facts"])
        )
        move = stage(
            "confirm",
            "Considering your stated priority and these facts, confirm or revise your choice. The option order has changed; select the block ID you actually want.",
            extra,
            finite=True,
        )
        final = proposal
        timing = "before_final_choice"
        if move != candidate:
            final = stage(
                "final_explanation",
                "Your FINAL choice is block "
                + move
                + ". In at most two sentences explain why you made that actual choice. "
                + intent_text
                + ' Return only {"intent":"","reason":""} with the empty strings filled.',
                "\nFinal choice: "
                + move
                + "\nVerified visible facts: "
                + fact_line(visible_facts(packet, move)),
                include_move=False,
            )
            timing = "after_revised_choice"
        record["final_explanation"] = dict(
            move=move, intent=final["intent"], reason=final["reason"], source="model", timing=timing
        )
        record.update(
            reason=final["reason"],
            reason_timing=timing,
            reason_for_move=move,
            candidate_changed=move != candidate,
            intent={
                "choice": final["intent"],
                "source": "model_self_report",
                "for_move": move,
                "timing": timing,
            },
        )
    else:
        raise ValueError("Current protocol supports direct or intent_then_choose")
    record.update(
        final_move=move,
        final_facts=visible_facts(packet, move),
        post=None,
        choice_source="model",
        status="chosen",
        output_chars=sum((c.get("output_chars", 0) for c in record["calls"])),
    )
    store.save_action(record)
    return record
