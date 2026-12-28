from src.opd.extensions import DisabledInBaseline, mark_called


class MemoryStore:
    def write(self, agent_id: int, memory_item: dict) -> None:
        mark_called()
        raise DisabledInBaseline("explicit memory is disabled in baseline")

    def retrieve(self, agent_id: int, query_context: dict, k: int):
        mark_called()
        raise DisabledInBaseline("explicit memory is disabled in baseline")
