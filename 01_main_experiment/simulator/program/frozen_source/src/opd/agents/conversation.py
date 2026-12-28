"""Short-lived Concordia-style conversation. Discarded after one activation."""

from __future__ import annotations


class ConversationClosedError(RuntimeError):
    pass


class Conversation:
    def __init__(self) -> None:
        self.messages: list[dict[str, str]] = []
        self.closed = False

    def append(self, role: str, content: str) -> None:
        if self.closed:
            raise ConversationClosedError("cannot append to a discarded conversation")
        self.messages.append({"role": role, "content": content})

    def snapshot(self) -> list[dict[str, str]]:
        return [dict(message) for message in self.messages]

    def close_and_discard(self) -> None:
        self.closed = True
        self.messages = []


class ConversationFactory:
    def __init__(self) -> None:
        self.created = 0
        self.discarded = 0
        self._live: list[Conversation] = []

    def fresh(self) -> Conversation:
        conversation = Conversation()
        self.created += 1
        self._live.append(conversation)
        return conversation

    def discard(self, conversation: Conversation) -> None:
        conversation.close_and_discard()
        self.discarded += 1
