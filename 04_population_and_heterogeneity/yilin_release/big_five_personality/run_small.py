"""Very small societies: same environment, prompt and settings as the size experiment, with fewer blocks and a
smaller block capacity. No persona, no board. Results go to results/small/ (kept apart from the 9-block runs).

Map key -> (blocks, capacity H, initial populations). Density is 0.5 overall, so N = blocks * H / 2 and the optimum
puts H/2 residents in every block. Initial populations follow the var0.7 density pattern scaled to the map.
Usage: python run_small.py --models qwen3-8b qwen3-32b o3-mini gpt-5.6-luna --seeds 20
"""
import argparse
import inspect
import json
import os
import shutil
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

import run_group as R

MAPS = {
    "B4H2": (4, 2, [2, 1, 1, 0]),                     # N=4, 2x2 city
    "B4H4": (4, 4, [3, 2, 2, 1]),                     # N=8
    "B4H6": (4, 6, [5, 3, 2, 2]),                     # N=12
    "B4H10": (4, 10, [8, 6, 3, 3]),                   # N=20
    "B9H2": (9, 2, [1, 1, 1, 2, 1, 1, 1, 1, 0]),      # N=9, 3x3 city as in the main experiments
    "B9H4": (9, 4, [2, 2, 2, 3, 1, 1, 3, 3, 1]),      # N=18
}
OUT = os.path.join(R.ROOT, "results", "small")


def run_one(model, key, seed, max_steps, slot):
    nb, H, pops = MAPS[key]
    assert len(pops) == nb and sum(pops) * 2 == nb * H
    label = f"var0.7_none_{key}"
    parent = os.path.join(OUT, f"seed{seed}")
    run_dir = os.path.join(parent, model, f"no_bbs_{label}")
    if os.path.exists(os.path.join(run_dir, "simulation_state.json")):
        return f"skip (done) {model} {key} seed{seed}"
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    agents = [{"agent_id": f"R{i}", "residence": str(b), "persona_label": "none"}
              for i, b in enumerate(b for b, p in enumerate(pops) for _ in range(p))]
    agents_path = os.path.join(run_dir, "agents_init.json")
    json.dump(agents, open(agents_path, "w", encoding="utf-8"), indent=1)
    config = yaml.safe_load(open(os.path.join(R.SIM, "config.yaml"), encoding="utf-8"))
    config["simulation"].update(experiment_mode="original", gsd_level=1, max_steps=max_steps,
                                stop_condition="convergence", random_seed=seed)
    config["schelling_model"]["num_blocks"] = nb
    config["schelling_model"]["block_capacity"] = H
    try:
        kw = {"visual_slot_index": slot}
        if "run_name" in inspect.signature(R.SchellingSimulation.__init__).parameters:  # Mac mini engine
            kw["run_name"] = model
        sim = R.SchellingSimulation(config, model, R.PLATFORM, None, False, label, seed, parent, **kw)
        sim.load_agents(agents_path)
        _, conv = sim.run()
        calls = sum(l.n_calls for l in sim.llms.values()) if hasattr(sim, "llms") else sim.llm.n_calls
        return f"done {model} {key} seed{seed} conv_step={conv} calls={calls} failed={getattr(sim, 'n_failed_decisions', 0)}"
    except Exception:
        return f"FAILED {model} {key} seed{seed}\n{traceback.format_exc()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3-8b", "qwen3-32b", "o3-mini", "gpt-5.6-luna"])
    ap.add_argument("--maps", nargs="+", default=list(MAPS))
    ap.add_argument("--seeds", type=int, default=20, help="number of seeds, starting at 42")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    jobs = [(m, k, s) for k in args.maps for m in args.models for s in range(42, 42 + args.seeds)]
    bad = R.preflight([(m,) for m in args.models]) if hasattr(R, "preflight") else {}
    jobs = [j for j in jobs if j[0] not in bad]
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run_one, m, k, s, args.max_steps, i % 20) for i, (m, k, s) in enumerate(jobs)]
        for fut in as_completed(futs):
            print(fut.result(), flush=True)
    import capped_llm
    print("ALL DONE.", "key switches:", getattr(capped_llm, "_SWITCHED", {}), flush=True)


if __name__ == "__main__":
    main()
