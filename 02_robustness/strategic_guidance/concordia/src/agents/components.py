"""Concordia components. Memory stores only strings passed to observe().

gdm-concordia 2.4.0 has no Big Five class. The five scores are stored in
Concordia's Constant component and shown as one shared personality string.
"""

BIG_FIVE = (
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
)

DEFAULT_GOAL = (
    "Weigh your own payoff against the sum of payoffs of all other residents. "
    "Consider both the benefits and costs to yourself and to others when choosing "
    "an action or making a public statement. Use your role or personality to guide "
    "how you balance these interests; no fixed weight is imposed. "
    "Base the tradeoff on the visible facts and acknowledge unknown outcomes."
)


def normalize_big_five(scores):
    if not isinstance(scores, dict):
        raise ValueError("Big Five scores must be a mapping")
    normalized = {}
    for name in BIG_FIVE:
        if name not in scores:
            raise ValueError(f"Big Five is missing {name}")
        value = float(scores[name])
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
        normalized[name] = value
    return normalized


def big_five_text(scores):
    normalized = normalize_big_five(scores)
    parts = [f"{name} {normalized[name]:.2f}" for name in BIG_FIVE]
    return "Your Big Five scores from 0 to 1: " + ", ".join(parts) + "."


def build_agent(agent_name, personality, on_act, big_five=None, goal=DEFAULT_GOAL):
    from concordia.agents.entity_agent import EntityAgent
    from concordia.typing import entity_component

    class PersonalityComponent(entity_component.ContextComponent):
        def __init__(self, text):
            self._text = text or ""

        def pre_act(self, action_spec):
            del action_spec
            return self._text

        def get_state(self):
            return {"text": self._text}

        def set_state(self, state):
            self._text = str(state.get("text", ""))

    class GoalComponent(entity_component.ContextComponent):
        """A stated decision goal, separate from persona and factual memory."""

        def __init__(self, text):
            self.set_state({"text": text})

        def pre_act(self, action_spec):
            del action_spec
            return self._text

        def get_state(self):
            return {"text": self._text}

        def set_state(self, state):
            text = state.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("The agent goal must be nonempty text")
            self._text = text

    class ObservationMemory(entity_component.ContextComponent):
        def __init__(self):
            self._events = []
            self._pending = None

        def pre_observe(self, observation):
            self._pending = observation
            return ""

        def update(self):
            if self._pending is not None:
                self._events.append(self._pending)
                self._pending = None

        def pre_act(self, action_spec):
            del action_spec
            return "\n".join(self._events)

        def get_state(self):
            return {"events": list(self._events)}

        def set_state(self, state):
            self._events = [str(item) for item in state.get("events", [])]

    class MigrationAct(entity_component.ActingComponent):
        def __init__(self, callback):
            self._callback = callback
            self._last = ""

        def get_action_attempt(self, context, action_spec):
            del action_spec
            self._last = self._callback(dict(context))
            return self._last

        def get_state(self):
            return {"last": self._last}

        def set_state(self, state):
            self._last = str(state.get("last", ""))

    if big_five:
        from concordia.components.agent.constant import Constant

        class BigFive(Constant):
            """Shared Big Five vector. pre_act returns the score sentence."""

            def __init__(self, scores):
                self._scores = normalize_big_five(scores)
                super().__init__(
                    state=big_five_text(self._scores),
                    pre_act_label="Big Five personality",
                )

            def pre_act(self, action_spec):
                del action_spec
                return self._state

            def get_state(self):
                return {"scores": dict(self._scores), "state": self._state}

            def set_state(self, state):
                self._scores = normalize_big_five(state.get("scores") or {})
                self._state = big_five_text(self._scores)

        personality_component = BigFive(big_five)
    else:
        personality_component = PersonalityComponent(personality)

    return EntityAgent(
        agent_name=agent_name,
        act_component=MigrationAct(on_act),
        context_components={
            "goal": GoalComponent(goal),
            "personality": personality_component,
            "memory": ObservationMemory(),
        },
    )
