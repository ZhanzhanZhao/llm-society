"""Dispatch the current short decision protocol and preserve failures."""


class DecisionHalt(Exception):
    def __init__(self, record):
        super().__init__(record.get("status", "halted"))
        self.record = record


def advance_decision(
    model,
    packet,
    record,
    store,
    *,
    temperature=0.7,
    top_p=0.9,
    max_tokens=800,
    seed=None,
    network_attempts=3,
    parse_attempts=3,
    pause=0,
    memory_text="",
    personality_text=None,
    goal_text=None,
):
    """Continue one action from the last saved stage. Save the candidate before the check."""
    from experiments.decision import decide

    return decide(
        model,
        packet,
        record,
        store,
        memory_text=memory_text,
        personality_text=personality_text,
        goal_text=goal_text,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
        parse_attempts=parse_attempts,
    )
