"""State visibility is independent of the message board."""

from environment.payoff import scenarios

UNKNOWN_FIELDS = (
    "pop_str",
    "density",
    "self_reward",
    "d_self",
    "d_collective",
    "d_others",
    "self_direction",
    "others_direction",
    "collective_direction",
    "tradeoff",
)
SOCIAL_FIELDS = (
    "d_collective",
    "d_others",
    "others_direction",
    "collective_direction",
    "tradeoff",
)


def _unknown_card():
    card = {key: "unknown" for key in UNKNOWN_FIELDS}
    card["observable"] = False
    card["legal"] = "unknown"
    return card


def _round_card(card):
    out = {}
    for key, value in card.items():
        out[key] = (
            round(value, 6) if isinstance(value, float) and not key.startswith("d_") else value
        )
    return out


def public_cards(
    populations,
    origin,
    capacity,
    utility_m,
    visible,
    state_visibility,
    utility_kind="paper",
    fields=None,
):
    """Option cards safe to show the model.

    Hidden blocks stay in the list so a missing id cannot reveal capacity.
    Explicit field controls are independent of spatial visibility. The legacy
    mode hides social fields outside 'all'; that does not imply underivability.
    """
    populations = {str(k): int(v) for k, v in populations.items()}
    origin = str(origin)
    visible = {str(bid) for bid in visible}
    legal = scenarios(populations, origin, capacity, utility_m, kind=utility_kind)
    cards = {}
    for bid in sorted(populations, key=int):
        if bid not in visible:
            cards[bid] = _unknown_card()
            continue
        if bid not in legal:
            cards[bid] = {
                "observable": True,
                "legal": False,
                "reason": "full",
                "pop_str": f"{populations[bid]}/{capacity}",
                "density": round(populations[bid] / capacity, 6),
                "self_reward": "unknown",
                "d_self": "unknown",
                "self_direction": "unknown",
                "d_others": "unknown",
                "others_direction": "unknown",
                "d_collective": "unknown",
                "collective_direction": "unknown",
                "tradeoff": "unknown",
            }
            continue
        row = _round_card(legal[bid])
        row["observable"] = True
        row["legal"] = True
        if fields is None and state_visibility != "all":
            for key in SOCIAL_FIELDS:
                row[key] = "unknown"
        cards[bid] = row
    if fields is not None:
        groups = {
            "density": ("pop_str", "density"),
            "self": ("self_reward", "d_self", "self_direction"),
            "others": ("d_others", "others_direction"),
            "collective": ("d_collective", "collective_direction"),
        }
        for row in cards.values():
            for group, keys in groups.items():
                if not fields.get(group, False):
                    for key in keys:
                        row[key] = "unknown"
            if not (fields.get("self") and fields.get("others")):
                row["tradeoff"] = "unknown"
    return cards


def public_history(history, visible, limit=10):
    """Moves with hidden endpoints removed. No population numbers.

    The default keeps the last 10 visible events.
    limit=None returns every visible line so a later prompt can record how many it dropped.
    """
    visible = {str(bid) for bid in visible}
    lines = []
    for item in history:
        origin = str(item.get("from_block", ""))
        target = str(item.get("to_block", ""))
        if not item.get("moved"):
            continue
        see_from = origin in visible
        see_to = target in visible
        if see_from and see_to:
            lines.append(f"A resident moved from block {origin} to block {target}.")
        elif see_to:
            lines.append(f"A resident moved into block {target}. The origin is outside your view.")
        elif see_from:
            lines.append(
                f"A resident moved out of block {origin}. The destination is outside your view."
            )
    if limit is None:
        return lines
    if int(limit) < 0:
        raise ValueError("History limit must be nonnegative")
    return lines[-int(limit) :] if int(limit) else []


def build_packet(
    city, grid, agent_id, state_visibility, board_lines, history, personality, guidance
):
    controls = (
        state_visibility if isinstance(state_visibility, dict) else {"mode": state_visibility}
    )
    state_visibility = controls["mode"]
    origin = city.locations[agent_id]
    visible = grid.visible(origin, state_visibility)
    cards = public_cards(
        city.populations,
        origin,
        city.capacity,
        city.utility_m,
        visible,
        state_visibility,
        utility_kind=city.utility_kind,
        fields=controls.get("fields"),
    )
    all_lines = public_history(history, visible, limit=None)
    lines = all_lines[-10:]
    observation = {
        "agent_id": agent_id,
        "origin": origin,
        "state_visibility": state_visibility,
        "visible_fields": controls.get("fields"),
        "visible_blocks": sorted(visible, key=int),
        "city_block_ids": grid.ids(),
        "option_cards": cards,
        "visible_migration_history": lines,
        "migration_history_all": all_lines,
        "board_messages": list(board_lines),
        "personality": personality or "",
        "guidance": guidance or "",
    }
    return observation
