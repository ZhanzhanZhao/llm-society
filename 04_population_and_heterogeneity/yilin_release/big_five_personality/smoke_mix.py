"""One-step smoke tests on 9 agents for mixed-model societies and partial-persona societies.

  python smoke_mix.py mix   gpt-5.6-luna qwen3-8b        5 agents on the first model, 4 on the second
  python smoke_mix.py mixid gpt-5.6-luna qwen3-8b        same, with the identity note
  python smoke_mix.py share qwen3-8b A55 40              persona for that share of the agents
Output goes to results/smoke_<kind>/ (never results/group).
"""
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import yaml  # noqa: E402
from capped_llm import PLATFORM  # noqa: E402
import run_group as g  # noqa: E402
from src.simulation.engine import SchellingSimulation  # noqa: E402

kind = sys.argv[1]
out = os.path.join(ROOT, "results", f"smoke_{kind}")
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
N = 9
if kind in ("mix", "mixid"):
    ego, alt = sys.argv[2], sys.argv[3]
    agents = g.build_mix_agents(ego, alt, "alt40", 42)[:N]
    for i, a in enumerate(agents):  # fixed 5 + 4 split for the smoke test
        own, other = (ego, alt) if i < 5 else (alt, ego)
        a["model"] = own
        if kind == "mixid":
            a["identity_note"] = g.IDENTITY.format(own=g.DISPLAY[own], other=g.DISPLAY[other])
    model, run_name = ego, f"{g.MIX_PREFIX}{ego}__{alt}"
else:
    model = run_name = sys.argv[2]
    base = g.build_agents(f"{sys.argv[3]}_p{sys.argv[4]}", "A", "text", 42)
    on = g.stratified_subset([a["residence"] for a in base[:N]], 42, int(sys.argv[4]) / 100)
    text = next(a["personality"] for a in base if "personality" in a)
    agents = [{"agent_id": a["agent_id"], "residence": a["residence"], "persona_label": "persona" if x else "plain",
               **({"personality": text} if x else {})} for a, x in zip(base[:N], on)]
path = os.path.join(out, "agents.json")
json.dump(agents, open(path, "w", encoding="utf-8"), indent=1)
cfg = yaml.safe_load(open(os.path.join(ROOT, "sim", "config.yaml"), encoding="utf-8"))
cfg["simulation"].update(experiment_mode="original", gsd_level=1, max_steps=1, stop_condition="fixed_steps")
sim = SchellingSimulation(cfg, model, PLATFORM, None, False, "smoke", 42, out, run_name=run_name)
sim.keep_prompts = True
sim.load_agents(path)
rd, _ = sim.run()
state = json.load(open(os.path.join(rd, "simulation_state.json")))
print("run dir:", os.path.relpath(rd, ROOT))
print("n_failed_decisions:", state["n_failed_decisions"], "| tokens_by_model:", json.dumps(state["tokens_by_model"]))
print("agents with persona:", sum(bool(a.get("personality")) for a in agents), "of", len(agents))
shown = set()
for a in agents:
    tag = (a.get("model", model), a["persona_label"])
    if tag in shown:
        continue
    shown.add(tag)
    prof = json.load(open(os.path.join(rd, "trajectories", f"{a['agent_id']}.json"), encoding="utf-8"))["agent_profile"]
    print(f"\n--- {a['agent_id']} profile model={prof['model']} label={prof['persona_label']}: first 6 prompt lines")
    print("\n".join(sim.first_prompts[a["agent_id"]].split("\n")[:6]))
