"""Program outcome labels; self-reported intent is not verified motivation."""


def classify_deltas(d_self, d_others, d_collective):
    """Paper classes use self against collective. The older both_loss uses self against others."""
    from environment.payoff import direction

    self_direction = direction(d_self)
    others_direction = None if d_others is None else direction(d_others)
    collective_direction = direction(d_collective)
    return {
        "self_direction": self_direction,
        "others_direction": others_direction,
        "collective_direction": collective_direction,
        "self_others_loss": self_direction == "loss" and others_direction == "loss",
        "self_collective_loss": self_direction == "loss" and collective_direction == "loss",
        "strict_altruism": self_direction == "loss" and collective_direction == "gain",
        "costless_altruism": self_direction == "unchanged" and collective_direction == "gain",
        "selfish_gain": self_direction == "gain" and collective_direction == "loss",
        "win_win": self_direction == "gain" and others_direction == "gain",
        "outcome_altruism": others_direction == "gain",
    }


def label_altruism(record):
    execution = record.get("execution") or {}
    ds, dt = execution.get("d_self"), execution.get("d_collective")
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in (ds, dt)):
        return record
    other = execution.get("d_others")
    if not isinstance(other, (int, float)) or isinstance(other, bool):
        other = None
    record["altruism"] = classify_deltas(ds, other, dt)
    record["altruism"]["self_reported_intent"] = (record.get("intent") or {}).get("choice")
    record["altruism"]["intent_is_verified_motivation"] = False
    return record
