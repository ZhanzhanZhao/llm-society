"""Token totals and list-price estimates per model for finished group runs (from simulation_state.json)."""
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, "sim")
from capped_llm import estimate_cost_usd  # noqa: E402

agg = defaultdict(lambda: [0, 0, 0, 0.0])
for sp in glob.glob(os.path.join("results", "group", "seed*", "*", "*", "simulation_state.json")):
    model, name = sp.split(os.sep)[-3:-1]
    st = json.load(open(sp))
    batch = "round2 (tune/size)" if any(k in name for k in ("_H10", "_H22", "_H100", "A5_", "A6_", "O6_", "OA6_")) \
        or (model in ("o3-mini", "gpt-5.6-luna")) else "round1"
    a = agg[(batch, model)]
    a[0] += 1
    a[1] += st.get("prompt_tokens", 0)
    a[2] += st.get("completion_tokens", 0)
    a[3] += estimate_cost_usd(model, st.get("prompt_tokens", 0), st.get("completion_tokens", 0))
tot = defaultdict(float)
for (batch, model), (n, p, c, usd) in sorted(agg.items()):
    print(f"{batch:20s} {model:14s} runs={n:3d} in={p / 1e6:7.1f}M out={c / 1e6:6.2f}M list-price est=${usd:7.1f}")
    tot[batch] += usd
print({k: round(v, 1) for k, v in tot.items()})
