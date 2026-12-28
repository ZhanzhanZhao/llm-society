"""Ex-ante unknown does not suppress an allowed ex-post personal experience."""


def add_experienced_self(note, record):
    fields = record["observation"].get("visible_fields") or {}
    e = record["execution"]
    if not fields.get("self", False):
        return
    note["d_self"] = e["d_self"]
    note["feedback_source"] = "experienced_personal_payoff"
