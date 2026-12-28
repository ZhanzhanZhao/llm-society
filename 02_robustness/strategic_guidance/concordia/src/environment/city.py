"""City state. Only this module changes population and location."""

from environment.layouts import agents, populations
from environment.payoff import collective_reward, scenarios, utility


class City:
    def __init__(
        self, populations_by_block, locations, capacity=50, utility_m=0.5, utility_kind="paper"
    ):
        self.capacity = int(capacity)
        self.utility_m = float(utility_m)
        self.utility_kind = utility_kind
        utility(0, self.utility_m, self.utility_kind)
        if self.capacity < 1:
            raise ValueError("Capacity must be positive")
        self.populations = {str(k): int(v) for k, v in populations_by_block.items()}
        self.locations = {str(k): str(v) for k, v in locations.items()}
        self._check_counts()

    @classmethod
    def from_layout(cls, kind, seed, capacity=50, utility_m=0.5, gear=None, gears=5):
        counts = populations(kind, seed, gear=gear, gears=gears)
        people = agents(kind, seed, gear=gear, gears=gears)
        return cls(
            {str(i): n for i, n in enumerate(counts)},
            {person["agent_id"]: person["location"] for person in people},
            capacity,
            utility_m,
        )

    def _check_counts(self):
        if any(n < 0 or n > self.capacity for n in self.populations.values()):
            raise ValueError("Population outside capacity")
        tallies = {bid: 0 for bid in self.populations}
        for location in self.locations.values():
            tallies[location] += 1
        if tallies != self.populations:
            raise ValueError("Agent locations do not match block populations")

    def fingerprint(self):
        return {
            "populations": dict(self.populations),
            "locations": dict(self.locations),
        }

    def restore(self, fingerprint):
        self.populations = {str(k): int(v) for k, v in fingerprint["populations"].items()}
        self.locations = {str(k): str(v) for k, v in fingerprint["locations"].items()}
        self._check_counts()

    def true_cards(self, origin):
        return scenarios(
            self.populations, origin, self.capacity, self.utility_m, kind=self.utility_kind
        )

    def preview(self, agent_id, target):
        origin = self.locations[agent_id]
        target = str(target)
        cards = self.true_cards(origin)
        if target not in cards:
            return None
        row = dict(cards[target])
        row["origin"] = origin
        row["target"] = target
        return row

    def execute(self, agent_id, target):
        """Apply a parsed choice.

        An illegal or unknown target does not become a stay. The resident
        remains in place and the result status is `rejected_illegal`.
        A chosen current block is the only voluntary stay.
        """
        origin = self.locations[agent_id]
        target = str(target)
        before = self.fingerprint()
        before_self = utility(
            self.populations[origin] / self.capacity, self.utility_m, self.utility_kind
        )
        before_collective = collective_reward(
            self.populations, self.capacity, self.utility_m, self.utility_kind
        )
        if target not in self.populations or target not in self.true_cards(origin):
            return {
                "status": "rejected_illegal",
                "executed": False,
                "voluntary_stay": False,
                "origin": origin,
                "target": target,
                "location_after": origin,
                "before": before,
                "after": self.fingerprint(),
                "tradeoff": None,
                "d_self": None,
                "d_others": None,
                "d_collective": None,
            }
        row = self.preview(agent_id, target)
        if target != origin:
            self.populations[origin] -= 1
            self.populations[target] += 1
            self.locations[agent_id] = target
        after_self = utility(
            self.populations[self.locations[agent_id]] / self.capacity,
            self.utility_m,
            self.utility_kind,
        )
        after_collective = collective_reward(
            self.populations, self.capacity, self.utility_m, self.utility_kind
        )
        self._check_counts()
        moved = target != origin
        return {
            "status": "executed_move" if moved else "executed_stay",
            "executed": True,
            "voluntary_stay": not moved,
            "origin": origin,
            "target": target,
            "location_after": self.locations[agent_id],
            "before": before,
            "after": self.fingerprint(),
            "tradeoff": row["tradeoff"],
            "self_direction": row["self_direction"],
            "others_direction": row["others_direction"],
            "collective_direction": row["collective_direction"],
            "d_self": after_self - before_self,
            "d_collective": after_collective - before_collective,
            "d_others": (after_collective - before_collective) - (after_self - before_self),
        }
