from src.opd.extensions import DisabledInBaseline, mark_called


class MessageBoard:
    def post(self, agent_id: int, content: dict) -> None:
        mark_called()
        raise DisabledInBaseline("message board is disabled in baseline")

    def visible_messages(self, agent_id: int) -> list:
        mark_called()
        raise DisabledInBaseline("message board is disabled in baseline")
