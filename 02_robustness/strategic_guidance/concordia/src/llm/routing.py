"""Fixed identities; two-model proportions are balanced within initial blocks."""

import copy
import math
import random


def assignment_for(initial, config, model_keys):
    ids = sorted(initial["locations"], key=lambda a: int(a[1:]))
    if "by_agent" in config:
        mapping = dict(config["by_agent"])
    elif "fractions" in config:
        fractions = config["fractions"]
        if len(fractions) != 2 or set(fractions) != set(model_keys):
            raise ValueError(
                "Proportional allocation supports two models; use explicit by_agent for more."
            )
        keys = list(fractions)
        f = float(fractions[keys[0]])
        if not 0 <= f <= 1 or abs(sum(fractions.values()) - 1) > 1e-9:
            raise ValueError("Model fractions must sum to one")
        rng = random.Random(config.get("seed", 0))
        blocks = {b: [] for b in initial["populations"]}
        for a, b in initial["locations"].items():
            blocks[b].append(a)
        counts = {b: math.floor(len(v) * f) for b, v in blocks.items()}
        wanted = math.floor(len(ids) * f + 0.5)
        order = list(blocks)
        rng.shuffle(order)
        order.sort(key=lambda b: len(blocks[b]) * f - counts[b], reverse=True)
        for b in order[: wanted - sum(counts.values())]:
            counts[b] += 1
        mapping = {}
        for b, agents in blocks.items():
            agents = sorted(agents, key=lambda a: int(a[1:]))
            rng.shuffle(agents)
            mapping.update({a: keys[0] if i < counts[b] else keys[1] for i, a in enumerate(agents)})
    else:
        if len(model_keys) != 1:
            raise ValueError("A mixed society requires a fixed model_assignment")
        mapping = dict.fromkeys(ids, next(iter(model_keys)))
    if set(mapping) != set(ids) or not set(mapping.values()) <= set(model_keys):
        raise ValueError("Every resident must map to an existing model exactly once")
    return mapping


class ModelRouter:
    def __init__(self, spec, clients=None):
        from llm.factory import build_model

        self.spec = spec
        self.profiles = spec["models"]
        self.assignment = {}
        self.clients = {}
        for key, cfg in self.profiles.items():
            single = copy.deepcopy(spec)
            single.pop("models", None)
            single["model"] = cfg
            single["sampling"].update(
                {
                    k: cfg[k]
                    for k in (
                        "temperature",
                        "top_p",
                        "max_tokens",
                        "network_attempts",
                        "parse_attempts",
                        "pause",
                    )
                    if k in cfg
                }
            )
            self.clients[key] = clients[key] if clients is not None else build_model(single)

    def bind(self, initial):
        self.assignment = assignment_for(
            initial, self.spec.get("model_assignment", {}), self.clients
        )

    def for_agent(self, agent):
        return self.clients[self.assignment[agent]]

    def key_for(self, agent):
        return self.assignment[agent]

    def sampling_for(self, agent):
        out = dict(self.spec["sampling"])
        cfg = self.profiles[self.key_for(agent)]
        out.update({k: cfg[k] for k in out if k in cfg})
        return out

    def configuration(self):
        return dict(
            type="fixed_model_router",
            by_agent=self.assignment,
            models={k: m.configuration() for k, m in self.clients.items()},
        )
