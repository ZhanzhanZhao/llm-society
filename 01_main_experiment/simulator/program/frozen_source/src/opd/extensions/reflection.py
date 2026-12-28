from src.opd.extensions import DisabledInBaseline, mark_called


class ReflectionComponent:
    def reflect(self, agent_id: int, outcome: dict) -> dict:
        mark_called()
        raise DisabledInBaseline("reflection is disabled in baseline")
