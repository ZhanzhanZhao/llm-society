"""Build and verify a position- and adjacency-balanced 40-order design."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
manifest = json.loads((ROOT / "outputs/questionnaire_conditions.json").read_text())
rng = random.Random(20261115)
labels = list(range(1, 41))
rng.shuffle(labels)
base = [0] + [((i + 1) // 2 if i % 2 else 40 - i // 2) for i in range(1, 40)]
orders = [[labels[(v + shift) % 40] for v in base] for shift in range(40)]
rng.shuffle(orders)
assert all(sorted(order) == list(range(1, 41)) for order in orders)
assert len({tuple(order) for order in orders}) == 40
assert all(len({row[col] for row in orders}) == 40 for col in range(40))
adjacent = Counter((row[i], row[i + 1]) for row in orders for i in range(39))
assert len(adjacent) == 40 * 39 and set(adjacent.values()) == {1}
manifest_hash = hashlib.sha256((ROOT / "outputs/questionnaire_conditions.json").read_bytes()).hexdigest()
design = {
    "schema": 1, "seed": 20261115, "conditions": len(manifest["conditions"]),
    "replicatesPerCondition": 40, "expectedResponses": 40 * len(manifest["conditions"]),
    "conditionManifestSHA256": manifest_hash,
    "orders": [{"orderID": f"order_{i + 1:02d}", "originalItemOrder": order}
               for i, order in enumerate(orders)],
    "checks": {"everyItemInEveryPositionExactlyOnce": True,
               "everyDirectedAdjacentPairExactlyOnce": True,
               "sharedOrdersAcrossAllConditions": True},
    "estimand": "Distribution across these 40 balanced question orders and service output variation.",
    "inference": "Descriptive paired comparisons, not independent human participants.",
    "replacementRule": "Supplement invalid responses using the identical question order and settings; use the first valid response.",
    "scoring": "Renumber displayed items 1-40, map responses back to original item IDs before scoring.",
}
path = ROOT / "outputs/questionnaire_repeated_design.json"
if path.exists():
    assert json.loads(path.read_text()) == design, "Do not change a frozen design."
else:
    path.write_text(json.dumps(design, indent=2) + "\n")
print(json.dumps({k: v for k, v in design.items() if k != "orders"}, indent=2))
