"""Clip history before it enters a prompt. The option table is never clipped."""

DEFAULT_LIMITS = {
    "personal_history": 3,
    "migration_history": 4,
    "board_messages": 8,
    "message_chars": 240,
}


def limits_of(packet):
    raw = dict(DEFAULT_LIMITS)
    raw.update(packet.get("context_limits") or {})
    return {key: int(raw[key]) for key in DEFAULT_LIMITS}


def clip_lines(lines, limit):
    if limit < 0:
        raise ValueError("History limits must be nonnegative")
    lines = list(lines or [])
    dropped = max(0, len(lines) - limit)
    return (lines[-limit:] if limit else []), dropped


def clip_board(messages, limit, chars):
    if limit < 0 or chars < 0:
        raise ValueError("Board limits must be nonnegative")
    messages = list(messages or [])
    dropped = max(0, len(messages) - limit)
    shown = []
    truncated = 0
    for item in messages[-limit:] if limit else []:
        copied = dict(item)
        content = str(copied.get("content", ""))
        if len(content) > chars:
            copied["content"] = content[:chars]
            truncated += 1
        shown.append(copied)
    return shown, dropped, truncated


def clip_memory(memory_text, limit):
    """Keep the last notes. Memory notes are single lines that start with OBS."""
    if limit < 0:
        raise ValueError("Memory limit must be nonnegative")
    text = memory_text or ""
    if not limit:
        return "", len(text.splitlines())
    notes = [line for line in text.splitlines() if line.startswith("OBS ")]
    if notes:
        dropped = max(0, len(notes) - limit)
        return "\n".join(notes[-limit:]), dropped
    if not text.strip():
        return "", 0
    return text, 0
