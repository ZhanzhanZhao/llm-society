from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.agents.resident import ResidentAgent
from src.environment.map import Map
from src.prompts import (
    construct_alpha_sweep_style_messages,
    construct_migration_messages,
    construct_migration_prompt,
)


def load_agents(agent_file_path: Path) -> List[ResidentAgent]:
    with agent_file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    residents: List[ResidentAgent] = []
    for i, d in enumerate(data):
        residents.append(
            ResidentAgent(
                agent_id=d.get("agent_id", f"R{i}"),
                residence=d["residence"],
                gender=d.get("gender", "Unknown"),
                personality=d.get("personality", ""),
            )
        )
    return residents


def resolve_agent_file(variance: str) -> Path:
    candidates = [
        Path(f"agent_initialization/citizens_var{variance}.json"),
        Path(f"agent_initialization/citizens_{variance}.json"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Agent file for variance={variance!r} not found. Tried: "
        + ", ".join(str(p) for p in candidates)
    )


def calculate_utility(density: float) -> float:
    if 0 <= density <= 0.5:
        return 2 * density
    return 0.5 + 2 * (1 - 0.5) * (1 - density)


def get_block_info(residents: List[ResidentAgent], block_id: str, block_capacity: int) -> Dict[str, Any]:
    pop = sum(1 for r in residents if r.current_location == block_id)
    return {"population": pop, "density": pop / block_capacity, "is_full": pop >= block_capacity}


def calculate_collective_reward(residents: List[ResidentAgent], block_ids: List[str], block_capacity: int) -> float:
    total = 0.0
    for bid in block_ids:
        info = get_block_info(residents, bid, block_capacity)
        total += info["population"] * calculate_utility(info["density"])
    return total


def calculate_hypothetical_scenarios(
    residents: List[ResidentAgent],
    agent: ResidentAgent,
    block_ids: List[str],
    block_capacity: int,
) -> Dict[str, Dict[str, Any]]:
    current_blk = agent.current_location
    curr_info = get_block_info(residents, current_blk, block_capacity)
    u_self_current = calculate_utility(curr_info["density"])
    u_sys_current = calculate_collective_reward(residents, block_ids, block_capacity)

    scenarios: Dict[str, Dict[str, Any]] = {}
    for target_blk in sorted(block_ids):
        if target_blk == current_blk:
            scenarios[target_blk] = {
                "pop_str": f"{curr_info['population']}/{block_capacity}",
                "density": curr_info["density"],
                "self_reward": u_self_current,
                "d_self": 0.0,
                "d_collective": 0.0,
            }
            continue

        original_loc = agent.current_location
        agent.current_location = target_blk
        new_target_info = get_block_info(residents, target_blk, block_capacity)
        u_self_new = calculate_utility(new_target_info["density"])
        u_sys_new = calculate_collective_reward(residents, block_ids, block_capacity)
        agent.current_location = original_loc

        scenarios[target_blk] = {
            "pop_str": f"{new_target_info['population']}/{block_capacity}",
            "density": new_target_info["density"],
            "self_reward": u_self_new,
            "d_self": u_self_new - u_self_current,
            "d_collective": u_sys_new - u_sys_current,
        }
    return scenarios


def render_messages(messages: List[Dict[str, str]]) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "unknown").upper()
        parts.append(f"===== {role} =====\n{m.get('content', '')}")
    return "\n\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preview the prompts each agent receives under the current config, without calling any model."
    )
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--condition", choices=["no_bbs", "with_bbs"], default="no_bbs")
    parser.add_argument("--variance", type=str, default="random")
    parser.add_argument("--model-platform", choices=["local", "api"], default="local", help="Use local/chat-message prompt or API/string prompt path.")
    parser.add_argument("--max-agents", type=int, default=None, help="Only dump the first N agents after runtime ordering.")
    parser.add_argument("--out-dir", type=str, default="prompt_previews")
    parser.add_argument("--write-md", action="store_true", help="Also write one markdown file per agent.")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    schelling_cfg = config["schelling_model"]
    sim_cfg = config.get("simulation", {})
    num_blocks = int(schelling_cfg["num_blocks"])
    block_capacity = int(schelling_cfg["block_capacity"])
    random_seed = int(sim_cfg.get("random_seed", 42))
    enable_bbs = args.condition == "with_bbs"
    use_explicit = bool(sim_cfg.get("use_explicit_calculation", False))
    enable_tools = bool(sim_cfg.get("enable_tools", False)) and args.model_platform == "local"
    prompt_variant = str(sim_cfg.get("prompt_variant", "default"))

    agent_file = resolve_agent_file(args.variance)
    residents = load_agents(agent_file)
    map_obj = Map(num_blocks, block_capacity)
    block_ids = sorted(map_obj.get_block_ids())

    # Match engine step-0 ordering: natural sort by R-number, then shuffle unless human_csv fixed order.
    use_fixed_order = False
    with agent_file.open("r", encoding="utf-8") as f:
        raw_agents = json.load(f)
        if raw_agents and isinstance(raw_agents, list) and raw_agents[0].get("source_type") == "human_csv":
            use_fixed_order = True

    agents = sorted(
        residents,
        key=lambda x: int(re.search(r"\d+", x.agent_id).group()) if re.search(r"\d+", x.agent_id) else x.agent_id,
    )
    if not use_fixed_order:
        # Python's random.shuffle is used by engine. Use a local copy of its behavior for exact step-0 order.
        import random

        random.seed(random_seed + 0)
        random.shuffle(agents)

    if args.max_agents is not None:
        agents = agents[: int(args.max_agents)]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"prompts_{args.condition}_var{args.variance}.jsonl"

    global_history: List[Dict[str, Any]] = []
    messages_board: Optional[List[Dict[str, Any]]] = [] if enable_bbs else None

    with jsonl_path.open("w", encoding="utf-8") as f:
        for order_idx, agent in enumerate(agents):
            options = {bid: get_block_info(residents, bid, block_capacity) for bid in block_ids}
            calculated_scenarios = (
                calculate_hypothetical_scenarios(residents, agent, block_ids, block_capacity)
                if use_explicit
                else None
            )

            if prompt_variant == "alpha_sweep_style":
                prompt_obj = construct_alpha_sweep_style_messages(
                    num_blocks,
                    0.5,
                    block_capacity,
                    agent,
                    options,
                    calculated_scenarios=calculated_scenarios,
                )
                rendered_prompt = render_messages(prompt_obj)
            elif args.model_platform == "local":
                prompt_obj: Any = construct_migration_messages(
                    num_blocks,
                    0.5,
                    block_capacity,
                    agent,
                    options,
                    agent.historical_trajectory,
                    global_history[-10:],
                    messages_board,
                    calculated_scenarios=calculated_scenarios,
                    enable_tools=enable_tools,
                    tool_max_calls=int(sim_cfg.get("tool_max_calls_per_turn", 1)),
                    prefer_structured_tools=bool(sim_cfg.get("prefer_structured_tools", True)),
                )
                rendered_prompt = render_messages(prompt_obj)
            else:
                prompt_obj = construct_migration_prompt(
                    num_blocks,
                    0.5,
                    block_capacity,
                    agent,
                    options,
                    agent.historical_trajectory,
                    global_history[-10:],
                    messages_board,
                    calculated_scenarios=calculated_scenarios,
                    enable_tools=False,
                    tool_max_calls=0,
                    prefer_structured_tools=False,
                )
                rendered_prompt = str(prompt_obj)

            row = {
                "step": 0,
                "order_index": order_idx,
                "agent_id": agent.agent_id,
                "current_location": agent.current_location,
                "condition": args.condition,
                "variance": args.variance,
                "model_platform": args.model_platform,
                "use_explicit_calculation": use_explicit,
                "enable_tools": enable_tools,
                "prompt": prompt_obj,
                "rendered_prompt": rendered_prompt,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

            if args.write_md:
                md_path = out_dir / f"step0_{order_idx:03d}_{agent.agent_id}.md"
                md_path.write_text(rendered_prompt, encoding="utf-8")

    print(f"[OK] wrote JSONL: {jsonl_path}")
    if args.write_md:
        print(f"[OK] wrote markdown prompts under: {out_dir}")


if __name__ == "__main__":
    main()

