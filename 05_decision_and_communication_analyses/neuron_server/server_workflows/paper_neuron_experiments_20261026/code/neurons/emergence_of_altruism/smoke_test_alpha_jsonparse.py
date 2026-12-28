from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from local_qwen_alpha_llm import LocalGenerateConfig, LocalQwenAlphaLLM
from src.environment.map import Map
from src.agents.resident import ResidentAgent
from src.prompts import construct_migration_messages
from src.simulation.langchain_decision_runner import run_langchain_decision_turn
from src.simulation.langchain_local_qwen import LangChainLocalQwenChatModel
from src.simulation.langchain_tools import build_langchain_tools


@dataclass
class ParseResult:
    ok: bool
    reason: str
    decision: Optional[Dict[str, Any]] = None


def robust_parse_decision(resp: str) -> ParseResult:
    """
    Mirrors engine._robust_generate_and_parse() key expectations:
    JSON object must contain keys: `thinking` and `move_to_block`.
    """
    resp = (resp or "").strip()
    if not resp:
        return ParseResult(ok=False, reason="empty_completion", decision=None)

    resp = (
        resp.replace("\u00a0", " ")
        .replace("\u200b", "")
        .replace("\u200e", "")
        .replace("\u200f", "")
        .replace("\uff0c", ",")
        .replace("\uff1a", ":")
        .replace("\uff1b", ";")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )

    # 1) Prefer ```json { ... } ``` blocks
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", resp, re.DOTALL)
    if not json_match:
        # 2) Also accept unlabeled ``` { ... } ```
        json_match = re.search(r"```\s*(\{.*?\})\s*```", resp, re.DOTALL)

    if json_match:
        json_str = json_match.group(1)
        try:
            data = json.loads(json_str)
            if "thinking" in data and "move_to_block" in data:
                return ParseResult(ok=True, reason="ok", decision=data)
        except json.JSONDecodeError:
            pass

    # 3) Fallback heuristic: try any {...} that might parse and contains keys
    idx = 0
    while True:
        start = resp.find("{", idx)
        if start == -1:
            break
        end = resp.rfind("}")
        if end != -1 and end > start:
            potential_json = resp[start : end + 1]
            try:
                data = json.loads(potential_json)
                if "thinking" in data and "move_to_block" in data:
                    return ParseResult(ok=True, reason="ok", decision=data)
            except json.JSONDecodeError:
                pass
        idx = start + 1

    return ParseResult(ok=False, reason="parse_failed", decision=None)


def load_residents(agent_file: str) -> List[ResidentAgent]:
    if not os.path.exists(agent_file):
        raise FileNotFoundError(agent_file)

    with open(agent_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    residents: List[ResidentAgent] = []
    for i, d in enumerate(data):
        agent_id = d.get("agent_id", f"R{i}")
        residence = d["residence"]
        gender = d.get("gender", "Unknown")
        personality = d.get("personality", "")
        residents.append(
            ResidentAgent(
                agent_id=agent_id,
                residence=residence,
                gender=gender,
                personality=personality,
            )
        )
    return residents


def build_options(residents: List[ResidentAgent], map_obj: Map, block_capacity: int) -> Dict[str, Dict[str, Any]]:
    options: Dict[str, Dict[str, Any]] = {}
    for bid in sorted(map_obj.get_block_ids()):
        pop = sum(1 for r in residents if r.current_location == bid)
        options[bid] = {
            "population": pop,
            "density": pop / block_capacity,
            "is_full": pop >= block_capacity,
        }
    return options


def main() -> None:
    ap = argparse.ArgumentParser(description="Smoke test JSON parsing stability for local_qwen_alpha alpha.")
    ap.add_argument("--alpha", type=float, default=3.0)
    ap.add_argument("--variance", type=str, default="random", help="Match citizens_var{variance}.json naming.")
    ap.add_argument("--condition", type=str, default="no_bbs", choices=["no_bbs", "with_bbs"])
    ap.add_argument("--n_samples", type=int, default=5, help="Number of generation attempts.")
    ap.add_argument("--enable_tools", action="store_true", default=False, help="Enable pythonREPL tool protocol.")
    ap.add_argument("--tool_max_calls", type=int, default=1)
    ap.add_argument("--tool_timeout_ms", type=int, default=1500)
    ap.add_argument("--prefer_structured_tools", action="store_true", default=True)

    ap.add_argument("--local_model_path", type=str, default="/workspace/data/models/Qwen2.5/text-generation-webui/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--local_lr_pt", type=str, default="pt/lr_l1_10.pt", help="Relative to repo root by default.")
    ap.add_argument("--nz_threshold", type=float, default=0.0)

    ap.add_argument("--local_device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--max_new_tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--use_cache", action="store_true", default=True)
    ap.add_argument("--no_use_cache", action="store_false", dest="use_cache")
    args = ap.parse_args()

    # Resolve lr path relative to repo root (emergence_of_altruism/ -> repo root is parents[1])
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    lr_pt = args.local_lr_pt
    if not os.path.isabs(lr_pt):
        lr_pt = os.path.join(repo_root, lr_pt)

    agent_file_var = f"agent_initialization/citizens_var{args.variance}.json"
    agent_file_label = f"agent_initialization/citizens_{args.variance}.json"
    if os.path.exists(agent_file_var):
        agent_file = agent_file_var
    elif os.path.exists(agent_file_label):
        agent_file = agent_file_label
    else:
        raise FileNotFoundError(f"Cannot find agent file for variance={args.variance}. Tried: {agent_file_var}, {agent_file_label}")

    # Load one simulation snapshot (we only test parsing, not full dynamics).
    residents = load_residents(agent_file)
    if not residents:
        raise RuntimeError("No residents loaded.")

    # Load prompt parameters from config.yaml (keep it minimal here).
    # We hardcode the same fields as engine prompt construction for consistency.
    num_blocks = 9
    block_capacity = 50

    map_obj = Map(num_blocks=num_blocks, block_capacity=block_capacity)
    options = build_options(residents, map_obj, block_capacity=block_capacity)

    # Pick the first agent as the test subject (stable and deterministic).
    resident = residents[0]

    history = getattr(resident, "historical_trajectory", [(0, resident.current_location)])
    recent_decisions: List[Dict[str, Any]] = []

    msgs = None
    if args.condition == "with_bbs":
        # Minimal message board snapshot: empty list is fine for prompt formatting.
        msgs = []

    prompt = construct_migration_messages(
        num_blocks,
        0.5,
        block_capacity,
        resident,
        options,
        history,
        recent_decisions,
        msgs,
        calculated_scenarios=None,
        enable_tools=bool(args.enable_tools),
        tool_max_calls=int(args.tool_max_calls),
        prefer_structured_tools=bool(args.prefer_structured_tools),
    )

    # Instantiate local alpha LLM
    llm = LocalQwenAlphaLLM(
        model_path=args.local_model_path,
        lr_pt=lr_pt,
        alpha=float(args.alpha),
        nz_threshold=float(args.nz_threshold),
        device=args.local_device,
        generate_cfg=None,  # we'll let defaults be overwritten below
    )
    # Patch generation config (small tweak without re-adding code paths).
    llm.generate_cfg.max_new_tokens = int(args.max_new_tokens)
    llm.generate_cfg.temperature = float(args.temperature)
    llm.generate_cfg.top_k = int(args.top_k)
    llm.generate_cfg.top_p = float(args.top_p)
    llm.generate_cfg.use_cache = bool(args.use_cache)
    lc_model = LangChainLocalQwenChatModel(
        model_path=args.local_model_path,
        lr_pt=lr_pt,
        alpha=float(args.alpha),
        nz_threshold=float(args.nz_threshold),
        device=args.local_device,
        generate_cfg=LocalGenerateConfig(
            max_new_tokens=int(args.max_new_tokens),
            temperature=float(args.temperature),
            top_k=int(args.top_k),
            top_p=float(args.top_p),
            use_cache=bool(args.use_cache),
        ),
    )

    allowed_moves = set(map_obj.get_block_ids())

    ok_parse = 0
    ok_move = 0
    failures: Dict[str, int] = {}

    print(f"[SmokeTest] alpha={args.alpha} condition={args.condition} n_samples={args.n_samples}")
    print(f"[SmokeTest] agent_file={agent_file} subject_agent={resident.agent_id} allowed_moves={sorted(allowed_moves)}")

    try:
        for i in range(args.n_samples):
            tools = build_langchain_tools(
                block_capacity=block_capacity,
                utility_m=0.5,
                pythonrepl_timeout_ms=int(args.tool_timeout_ms),
            )
            decision, text, tool_trace, raw_outputs = run_langchain_decision_turn(
                model=lc_model if args.enable_tools else lc_model,
                messages=prompt,
                tools=tools,
                max_tool_calls=int(args.tool_max_calls) if args.enable_tools else 0,
                max_parse_attempts=3,
                fallback_move_to_block=str(resident.current_location),
            )
            print(f"[{i+1}/{args.n_samples}] langchain_events={len(raw_outputs)} tool_calls={len(tool_trace)}")
            parsed = robust_parse_decision(text)
            if not parsed.ok or not parsed.decision:
                if decision and "thinking" in decision and "move_to_block" in decision:
                    parsed = ParseResult(ok=True, reason="langchain_decision", decision=decision)
                else:
                    failures[parsed.reason] = failures.get(parsed.reason, 0) + 1
                    print(f"[{i+1}/{args.n_samples}] parse_fail reason={parsed.reason}")
                    continue

            ok_parse += 1
            mv = parsed.decision.get("move_to_block")
            mv_str = str(mv) if mv is not None else None
            if mv_str in allowed_moves:
                ok_move += 1
                print(f"[{i+1}/{args.n_samples}] ok move_to_block={mv_str} tool_calls={len(tool_trace)}")
            else:
                failures["illegal_move"] = failures.get("illegal_move", 0) + 1
                print(f"[{i+1}/{args.n_samples}] illegal_move move_to_block={mv_str}")
    finally:
        try:
            llm.close()
        except Exception:
            pass
        try:
            lc_model.close()
        except Exception:
            pass

    print(f"[Summary] parse_ok={ok_parse}/{args.n_samples} move_ok={ok_move}/{args.n_samples}")
    if failures:
        print(f"[Failures] {failures}")


if __name__ == "__main__":
    main()

