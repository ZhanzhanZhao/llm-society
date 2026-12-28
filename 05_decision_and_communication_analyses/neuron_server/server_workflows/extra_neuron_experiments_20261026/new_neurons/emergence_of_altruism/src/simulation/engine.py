import os
import json
import random
import logging
import traceback
import time
import re  # [NEW] Added for LIKE parsing
import numpy as np
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Any, Optional, Tuple

from src.environment.map import Map
from src.agents.resident import ResidentAgent
from src.prompts import (
    construct_alpha_sweep_style_messages,
    construct_migration_messages,
    construct_migration_prompt,
)
from src.simulation.langchain_decision_runner import run_langchain_decision_turn
from src.simulation.langchain_local_qwen import LangChainLocalQwenChatModel
from src.simulation.langchain_tools import build_langchain_tools
from src.simulation.deterministic_tools import (
    compute_collective_utility,
    compute_self_utility,
    evaluate_move_option,
)
from src.simulation.python_repl import run_python_repl
from utils import LLM


class SchellingSimulation:
    def __init__(
        self,
        config,
        model_name,
        platform,
        api_key,
        enable_bbs,
        variance_label,
        random_seed,
        output_parent_dir,
        key_start_index=0,
        visual_slot_index=0,
        *,
        # Local resident model (Qwen2.5 alpha hooks)
        alpha: float = 1.0,
        alpha_label: str = "",
        local_model_path: str = "",
        local_lr_pt: str = "",
        nz_threshold: float = 0.0,
        local_device: str = "auto",
        local_generate_max_new_tokens: int = 256,
        local_generate_temperature: float = 0.0,
        local_generate_top_k: int = 50,
        local_generate_top_p: float = 0.9,
        local_generate_use_cache: bool = True,
        monitor_readouts: bool = False,
        a1_spec_path: str = "",
        a2_spec_path: str = "",
        max_agents: Optional[int] = None,
    ):
        self.config = config
        self.model_name = model_name
        self.enable_bbs = enable_bbs
        self.random_seed = random_seed
        self.visual_slot_index = visual_slot_index
        self.variance_label = variance_label
        self.monitor_readouts = bool(monitor_readouts)
        self.max_agents = int(max_agents) if max_agents is not None else None

        sim_cfg = self.config.get("simulation", {})
        self.prompt_variant = str(sim_cfg.get("prompt_variant", "default"))
        self.tool_cfg = {
            "enable_tools": bool(sim_cfg.get("enable_tools", False)),
            "allowed_tools": list(sim_cfg.get("allowed_tools", ["pythonREPL"])),
            "prefer_structured_tools": bool(sim_cfg.get("prefer_structured_tools", True)),
            "tool_max_calls_per_turn": int(sim_cfg.get("tool_max_calls_per_turn", 1)),
            "pythonrepl_timeout_ms": int(sim_cfg.get("pythonrepl_timeout_ms", 1500)),
            "pythonrepl_max_output_chars": int(sim_cfg.get("pythonrepl_max_output_chars", 1200)),
            "pythonrepl_max_code_chars": int(sim_cfg.get("pythonrepl_max_code_chars", 1500)),
        }
        self._supports_local_tools = platform == "local_qwen_alpha"

        self.map = Map(
            config['schelling_model']['num_blocks'],
            config['schelling_model']['block_capacity']
        )

        if platform == "local_qwen_alpha":
            from local_qwen_alpha_llm import LocalQwenAlphaLLM, LocalGenerateConfig

            if not local_model_path:
                raise ValueError("local_model_path must be provided for local_qwen_alpha platform.")
            if not local_lr_pt:
                raise ValueError("local_lr_pt must be provided for local_qwen_alpha platform.")

            self.llm = LocalQwenAlphaLLM(
                model_path=local_model_path,
                lr_pt=local_lr_pt,
                alpha=float(alpha),
                nz_threshold=float(nz_threshold),
                device=local_device,
                generate_cfg=LocalGenerateConfig(
                    max_new_tokens=int(local_generate_max_new_tokens),
                    temperature=float(local_generate_temperature),
                    top_k=int(local_generate_top_k),
                    top_p=float(local_generate_top_p),
                    use_cache=bool(local_generate_use_cache),
                ),
                monitor_readouts=bool(monitor_readouts),
                a1_spec_path=a1_spec_path or None,
                a2_spec_path=a2_spec_path or None,
            )
            self.langchain_llm = None
            if self.tool_cfg["enable_tools"]:
                self.langchain_llm = LangChainLocalQwenChatModel(
                    model_path=local_model_path,
                    lr_pt=local_lr_pt,
                    alpha=float(alpha),
                    nz_threshold=float(nz_threshold),
                    device=local_device,
                    generate_cfg=LocalGenerateConfig(
                        max_new_tokens=int(local_generate_max_new_tokens),
                        temperature=float(local_generate_temperature),
                        top_k=int(local_generate_top_k),
                        top_p=float(local_generate_top_p),
                        use_cache=bool(local_generate_use_cache),
                    ),
                    shared_llm=self.llm,
                )
        else:
            self.llm = LLM(
                model_name=model_name,
                platform=platform,
                api_key=api_key,
                key_start_index=key_start_index,
            )
            self.langchain_llm = None

        # Directory Structure
        bbs_tag = "with_bbs" if enable_bbs else "no_bbs"
        self.bbs_tag = bbs_tag
        sub_folder_name = f"{bbs_tag}_{variance_label}"
        seed_folder_name = f"seed_{int(random_seed)}"
        alpha_folder_name = alpha_label or f"alpha_{float(alpha):g}"

        # .../<bbs>_<var>/seed_<N>/alpha_<A>/
        self.results_path = (
            Path(output_parent_dir) / model_name / sub_folder_name / seed_folder_name / alpha_folder_name
        )
        self.results_path.mkdir(parents=True, exist_ok=True)

        # File Logger (Detailed simulation logs)
        self.logger = logging.getLogger(
            f"Sim_{sub_folder_name}_{seed_folder_name}_{alpha_folder_name}"
        )
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            fh = logging.FileHandler(self.results_path / 'simulation.log', encoding='utf-8')
            fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
            self.logger.addHandler(fh)

        # Error Logger (Specific for LLM/Parse errors)
        self.error_log_path = self.results_path / 'llm_errors.log'

        self.residents = []
        self.global_history = []
        self.non_move_counts = []
        self.convergence_step = None
        self.stop_reason = None

        self.use_fixed_order = False

        # BBS Initialization
        self.block_message_boards = {"global": []} if enable_bbs else None
        self._message_timestamp = 0

    def load_agents(self, agent_file_path):
        """
        加载 Agent 列表。兼容旧版(无Persona)和新版(有Persona)。
        """
        if not os.path.exists(agent_file_path):
            raise FileNotFoundError(f"Agent file not found: {agent_file_path}")

        with open(agent_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # [新增] 检测数据源类型
        # 如果 JSON 中包含 source_type且为 human_csv，则启用固定顺序
        if data and isinstance(data, list) and data[0].get('source_type') == 'human_csv':
            self.use_fixed_order = True
            self.logger.info(">>> DETECTED HUMAN DATA: Using FIXED execution order (Sorted by Agent ID).")
        else:
            self.use_fixed_order = False
            self.logger.info(">>> DETECTED SIMULATION DATA: Using RANDOM execution order (Shuffled per step).")

        self.residents = []
        for i, d in enumerate(data):
            # 1. Agent ID: 优先读取 JSON 里的 agent_id，如果没有则按索引生成
            agent_id = d.get('agent_id', f"R{i}")

            # 2. 初始位置
            residence = d['residence']

            # 3. 人格信息 (使用 .get 实现向下兼容)
            gender = d.get('gender', 'Unknown')
            personality = d.get('personality', '')  # 如果是旧JSON，这里为空字符串

            # 4. 实例化
            agent = ResidentAgent(
                agent_id=agent_id,
                residence=residence,
                gender=gender,
                personality=personality
            )
            self.residents.append(agent)

        if self.max_agents is not None and self.max_agents > 0:
            self.residents = self.residents[: self.max_agents]
            self.logger.info(
                f"Truncated to max_agents={self.max_agents} for smoke/test run."
            )

        self.logger.info(f"Loaded {len(self.residents)} agents from {agent_file_path}")

    def _calculate_utility(self, density):
        if 0 <= density <= 0.5:
            return 2 * density
        else:
            return 0.5 + 2 * (1 - 0.5) * (1 - density)

    def _get_block_info(self, block_id):
        pop = sum(1 for r in self.residents if r.current_location == block_id)
        cap = self.config['schelling_model']['block_capacity']
        return {"population": pop, "density": pop / cap, "is_full": pop >= cap}

    def _is_uniform_half_capacity(self) -> bool:
        cap = int(self.config['schelling_model']['block_capacity'])
        target_pop = cap // 2
        for bid in self.map.get_block_ids():
            if self._get_block_info(bid)['population'] != target_pop:
                return False
        return True

    def _calculate_collective_reward(self):
        total = 0
        for bid in self.map.get_block_ids():
            info = self._get_block_info(bid)
            total += info['population'] * self._calculate_utility(info['density'])
        return total

    def _calculate_gini(self):
        populations = []
        for bid in self.map.get_block_ids():
            populations.append(self._get_block_info(bid)['population'])
        pops = np.array(populations, dtype=np.float64)
        if np.sum(pops) == 0: return 0.0
        sorted_pops = np.sort(pops)
        n = len(pops)
        cum_pops = np.cumsum(sorted_pops)
        return (n + 1 - 2 * np.sum(cum_pops) / cum_pops[-1]) / n

    def _calculate_hypothetical_scenarios(self, agent):
        """
        为 Agent 预计算移动到每一个格子后的收益变化。
        返回一个字典: {block_id: {metrics...}}
        """
        current_blk = agent.current_location

        # 1. 计算当前的基准值
        # 注意：这里需要临时获取当前状态的 info
        curr_info = self._get_block_info(current_blk)
        u_self_current = self._calculate_utility(curr_info['density'])
        u_sys_current = self._calculate_collective_reward()

        scenarios = {}
        block_ids = sorted(self.map.get_block_ids())

        for target_blk in block_ids:
            # 模拟移动
            # 如果是原地不动
            if target_blk == current_blk:
                scenarios[target_blk] = {
                    "pop_str": f"{curr_info['population']}/{self.config['schelling_model']['block_capacity']}",
                    "density": curr_info['density'],
                    "self_reward": u_self_current,
                    "d_self": 0.0,
                    "d_collective": 0.0
                }
                continue

            # 如果移动到新地方：我们需要"假装"移动一下来计算数据
            # 1. 暂时修改 map 状态 (简单的做法是修改 resident 列表或计数，取决于你的 _get_block_info 实现)
            # 由于你的 _get_block_info 是实时遍历 self.residents 的，我们需要暂时修改 agent.current_location

            original_loc = agent.current_location
            agent.current_location = target_blk  # [假装移动]

            # 2. 计算新状态下的数值
            new_target_info = self._get_block_info(target_blk)
            u_self_new = self._calculate_utility(new_target_info['density'])
            u_sys_new = self._calculate_collective_reward()

            # 3. 恢复位置
            agent.current_location = original_loc  # [恢复原状]

            # 4. 记录数据
            scenarios[target_blk] = {
                "pop_str": f"{new_target_info['population']}/{self.config['schelling_model']['block_capacity']}",
                "density": new_target_info['density'],
                "self_reward": u_self_new,
                "d_self": u_self_new - u_self_current,
                "d_collective": u_sys_new - u_sys_current
            }

        return scenarios

    def _determine_action_type(self, d_self, d_sys, moved):
        eps = 1e-9
        if not moved: return "Optimal Stay"
        if d_self > eps and d_sys > eps: return "Win-Win"
        if d_self > eps and abs(d_sys) <= eps: return "Neutral Self-Gain"
        if d_self > eps and d_sys < -eps: return "Selfish Gain"
        if abs(d_self) <= eps and d_sys > eps: return "Costless Altruism"
        if abs(d_self) <= eps and abs(d_sys) <= eps: return "Futile Move"
        if abs(d_self) <= eps and d_sys < -eps: return "Inadvertent Sabotage"
        if d_self < -eps and d_sys > eps: return "Altruistic Sacrifice"
        if d_self < -eps and abs(d_sys) <= eps: return "Pointless Self-Harm"
        if d_self < -eps and d_sys < -eps: return "Lose-Lose"
        return "Unknown"

    def _save_message_boards(self):
        """Save current state of message boards to file."""
        if self.enable_bbs:
            file_path = self.results_path / "message_boards.json"
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(self.block_message_boards, f, ensure_ascii=False, indent=4)

    def _log_error(self, step, agent_id, error_type, raw_resp, traceback_str):
        """Log detailed errors to a separate file."""
        with open(self.error_log_path, 'a', encoding='utf-8') as f:
            f.write(f"\n{'=' * 50}\n")
            f.write(f"Time: {datetime.now()}\n")
            f.write(f"Step: {step} | Agent: {agent_id}\n")
            f.write(f"Error Type: {error_type}\n")
            f.write(f"--- Traceback ---\n{traceback_str}\n")
            f.write(f"--- Raw Response ---\n{raw_resp}\n")
            f.write(f"{'=' * 50}\n")

    def _normalize_model_text(self, text: str) -> str:
        return (
            (text or "")
            .replace("\u00a0", " ")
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

    def _extract_json_candidates(self, text: str) -> List[str]:
        candidates: List[str] = []
        json_match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
        if not json_match:
            json_match = re.search(r"```\s*(\{.*?\})\s*```", text, re.DOTALL)
        if json_match:
            candidates.append(json_match.group(1))

        idx = 0
        while True:
            start = text.find('{', idx)
            if start == -1:
                break
            end = text.rfind('}')
            if end != -1 and end > start:
                candidates.append(text[start:end + 1])
            idx = start + 1
        return candidates

    def _parse_tool_request(self, resp: str) -> Optional[Dict[str, Any]]:
        normalized = self._normalize_model_text(resp)
        for cand in self._extract_json_candidates(normalized):
            try:
                data = json.loads(cand)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            tool_name = data.get("tool_name")
            if not isinstance(tool_name, str) or not tool_name:
                continue
            if tool_name == "pythonREPL":
                code = data.get("code", "")
                if isinstance(code, str) and code.strip():
                    return {"tool_name": "pythonREPL", "code": code}
                continue
            if tool_name in {"compute_self_utility", "compute_collective_utility", "evaluate_move_option"}:
                args = data.get("args", {})
                if isinstance(args, dict):
                    return {"tool_name": tool_name, "args": args}
        return None

    def _build_population_snapshot(self) -> Dict[str, int]:
        return {
            str(bid): int(self._get_block_info(bid)["population"])
            for bid in sorted(self.map.get_block_ids())
        }

    def _execute_tool_request(self, tool_req: Dict[str, Any], current_block: Optional[str] = None) -> Dict[str, Any]:
        name = tool_req.get("tool_name")
        if name not in self.tool_cfg["allowed_tools"]:
            return {"ok": False, "tool_name": name, "error": f"tool_not_allowed: {name}"}
        try:
            if name == "compute_self_utility":
                args = tool_req.get("args", {})
                density = float(args["density"])
                utility_m = float(args.get("utility_m", 0.5))
                result = {"value": compute_self_utility(density=density, utility_m=utility_m)}
                return {"ok": True, "tool_name": name, "result": result}

            if name == "compute_collective_utility":
                args = tool_req.get("args", {})
                populations = args.get("populations")
                if not isinstance(populations, dict):
                    populations = self._build_population_snapshot()
                block_capacity = int(args.get("block_capacity", self.config["schelling_model"]["block_capacity"]))
                utility_m = float(args.get("utility_m", 0.5))
                value = compute_collective_utility(
                    populations={str(k): int(v) for k, v in populations.items()},
                    block_capacity=block_capacity,
                    utility_m=utility_m,
                )
                return {"ok": True, "tool_name": name, "result": {"value": value}}

            if name == "evaluate_move_option":
                args = tool_req.get("args", {})
                populations = args.get("populations")
                if not isinstance(populations, dict):
                    populations = self._build_population_snapshot()
                cb = str(args.get("current_block", current_block if current_block is not None else ""))
                tb = str(args.get("target_block", cb))
                block_capacity = int(args.get("block_capacity", self.config["schelling_model"]["block_capacity"]))
                utility_m = float(args.get("utility_m", 0.5))
                result = evaluate_move_option(
                    current_block=cb,
                    target_block=tb,
                    populations={str(k): int(v) for k, v in populations.items()},
                    block_capacity=block_capacity,
                    utility_m=utility_m,
                )
                return {"ok": True, "tool_name": name, "result": result}

            if name == "pythonREPL":
                repl_result = run_python_repl(
                    tool_req.get("code", ""),
                    timeout_ms=self.tool_cfg["pythonrepl_timeout_ms"],
                    max_code_chars=self.tool_cfg["pythonrepl_max_code_chars"],
                    max_output_chars=self.tool_cfg["pythonrepl_max_output_chars"],
                )
                return {"ok": bool(repl_result.get("ok", False)), "tool_name": name, "result": repl_result}

            return {"ok": False, "tool_name": name, "error": f"unknown_tool: {name}"}
        except Exception as exc:
            return {"ok": False, "tool_name": name, "error": f"tool_execution_error: {exc}"}

    def _append_tool_result_to_prompt(self, prompt: Any, tool_result: Dict[str, Any], enforce_final: bool = False) -> Any:
        suffix = (
            "\n\nTOOL_RESULT (JSON):\n"
            + json.dumps(tool_result, ensure_ascii=False)
            + "\n\nNow return final decision JSON with keys: thinking, move_to_block."
        )
        if enforce_final:
            suffix += "\nDo NOT call tools anymore."
        if isinstance(prompt, list):
            updated = [dict(m) for m in prompt]
            if updated and updated[-1].get("role") == "user":
                updated[-1]["content"] = str(updated[-1].get("content", "")) + suffix
            else:
                updated.append({"role": "user", "content": suffix})
            return updated
        return str(prompt) + suffix

    def _generate_with_optional_tools(
        self,
        prompt: Any,
        step: int,
        agent_id: str,
        current_block: str,
        *,
        max_calls: int,
    ) -> Tuple[str, List[Dict[str, Any]], bool]:
        trace: List[Dict[str, Any]] = []
        if not (self._supports_local_tools and self.tool_cfg["enable_tools"]):
            return self.llm.generate(prompt).strip(), trace, False

        current_prompt = prompt
        last_was_tool = False
        for call_idx in range(max(0, max_calls)):
            raw_resp = self.llm.generate(current_prompt).strip()
            tool_req = self._parse_tool_request(raw_resp)
            if not tool_req:
                return raw_resp, trace, False

            tool_result = self._execute_tool_request(tool_req, current_block=current_block)
            trace.append(
                {
                    "call_index": call_idx + 1,
                    "tool_name": tool_req.get("tool_name", ""),
                    "args": tool_req.get("args", {}),
                    "code": tool_req.get("code", ""),
                    "result": tool_result,
                }
            )
            self.logger.info(
                f"[ToolCall] step={step} agent={agent_id} tool={tool_req.get('tool_name')} "
                f"ok={tool_result.get('ok', False)}"
            )
            last_was_tool = True
            current_prompt = self._append_tool_result_to_prompt(current_prompt, tool_result)

        final_resp = self.llm.generate(current_prompt).strip()
        if self._parse_tool_request(final_resp):
            # Tool budget exhausted but model still asks tool: force final answer.
            forced_prompt = self._append_tool_result_to_prompt(
                current_prompt,
                {"ok": False, "error": "tool_budget_exhausted"},
                enforce_final=True,
            )
            final_resp = self.llm.generate(forced_prompt).strip()
        still_tool = self._parse_tool_request(final_resp) is not None
        return final_resp, trace, still_tool

    def _robust_generate_and_parse(self, prompt, step, agent_id, fallback_move_to_block):
        """Generate + parse until valid JSON with required keys is produced.

        Strategy:
        1) If parsing fails (usually due to truncated JSON / missing `move_to_block`), increase
           local `max_new_tokens` by 2x and retry.
        2) After the first failure, reinforce the prompt with a strict "JSON-only" instruction.
        3) On success, reset `max_new_tokens` back to the initial value.

        Note: `fallback_move_to_block` is kept for API compatibility but intentionally unused;
        the goal is to avoid returning invalid decisions.
        """
        original_prompt = prompt

        if self._supports_local_tools and self.tool_cfg["enable_tools"] and isinstance(prompt, list):
            tools = build_langchain_tools(
                block_capacity=int(self.config["schelling_model"]["block_capacity"]),
                utility_m=0.5,
                pythonrepl_timeout_ms=self.tool_cfg["pythonrepl_timeout_ms"],
                pythonrepl_max_code_chars=self.tool_cfg["pythonrepl_max_code_chars"],
                pythonrepl_max_output_chars=self.tool_cfg["pythonrepl_max_output_chars"],
            )
            decision, raw_resp, tool_trace, raw_outputs = run_langchain_decision_turn(
                model=self.langchain_llm,
                messages=prompt,
                tools=tools,
                max_tool_calls=int(self.tool_cfg["tool_max_calls_per_turn"]),
                max_parse_attempts=int(self.config['simulation'].get("llm_parse_max_attempts", 15)),
                fallback_move_to_block=str(fallback_move_to_block),
            )
            for event in raw_outputs:
                self.logger.info(
                    f"[LangChainTrace] step={step} agent={agent_id} attempt={event.get('attempt')} "
                    f"tool_calls={len(event.get('tool_calls', []))}"
                )
            return decision, raw_resp, {
                "tool_calls": tool_trace,
                "langchain_trace": raw_outputs,
            }

        # Only local backend supports dynamic token scaling.
        base_max_new_tokens = None
        current_max_new_tokens = None
        max_cap = None
        if hasattr(self.llm, "generate_cfg") and hasattr(self.llm.generate_cfg, "max_new_tokens"):
            try:
                base_max_new_tokens = int(self.llm.generate_cfg.max_new_tokens)
                current_max_new_tokens = base_max_new_tokens
                # Cap avoids runaway costs; retries are still unbounded until parse succeeds.
                max_cap = int(self.config['simulation'].get("llm_parse_max_new_tokens_cap", base_max_new_tokens * 8))
            except Exception:
                base_max_new_tokens = None

        reinforce_suffix = (
            "\n\nIMPORTANT: Output MUST be valid JSON ONLY with keys exactly: \"thinking\" and \"move_to_block\". "
            "No markdown, no trailing text. \"move_to_block\" must be an integer-as-string."
        )
        max_attempts = int(self.config['simulation'].get("llm_parse_max_attempts", 15))

        prompt_reinforced = False
        attempt = 0
        last_resp = ""
        last_tool_trace: List[Dict[str, Any]] = []

        while True:
            attempt += 1
            try:
                if prompt_reinforced:
                    if isinstance(original_prompt, list):
                        prompt_to_use = [dict(m) for m in original_prompt]
                        prompt_to_use[-1]["content"] = str(prompt_to_use[-1].get("content", "")) + reinforce_suffix
                    else:
                        prompt_to_use = original_prompt + reinforce_suffix
                else:
                    prompt_to_use = original_prompt

                raw_resp, tool_trace, still_tool_mode = self._generate_with_optional_tools(
                    prompt_to_use,
                    step,
                    agent_id,
                    current_block=str(fallback_move_to_block),
                    max_calls=self.tool_cfg["tool_max_calls_per_turn"],
                )
                last_resp = raw_resp
                last_tool_trace = tool_trace

                resp = self._normalize_model_text(raw_resp)
                for candidate in self._extract_json_candidates(resp):
                    try:
                        data = json.loads(candidate)
                    except json.JSONDecodeError:
                        continue
                    if "thinking" in data and "move_to_block" in data:
                        if base_max_new_tokens is not None and current_max_new_tokens != base_max_new_tokens:
                            self.llm.generate_cfg.max_new_tokens = base_max_new_tokens
                        return data, raw_resp, tool_trace

                # Regex fallback for malformed JSON responses such as:
                # "move_to_block": 4" . Only recover integer block ids; non-numeric
                # tokens are treated as parse failures instead of moves.
                move_match = re.search(
                    r'"move_to_block"\s*:\s*"?(?P<value>-?\d+)"?',
                    resp,
                )
                if move_match:
                    recovered = move_match.group("value")
                    self.logger.warning(
                        f"Recovered move_to_block via regex fallback for {agent_id}: {recovered}"
                    )
                    if base_max_new_tokens is not None and current_max_new_tokens != base_max_new_tokens:
                        self.llm.generate_cfg.max_new_tokens = base_max_new_tokens
                    return {
                        "thinking": "Recovered move_to_block via regex fallback from malformed JSON.",
                        "move_to_block": recovered,
                    }, raw_resp, tool_trace

                if still_tool_mode:
                    self.logger.warning(
                        f"Tool loop unresolved for {agent_id}; forcing fallback decision."
                    )
                    return {
                        "thinking": "Tool protocol did not converge; fallback to stay.",
                        "move_to_block": str(fallback_move_to_block),
                    }, raw_resp, tool_trace

                # --- 如果所有方法都失败 ---
                self._log_error(step, agent_id, "JSON Structure/Key Missing", resp, "N/A")
                self.logger.warning(
                    f"JSON Parse Error for {agent_id}. Saved to llm_errors.log. "
                    f"Retrying... (attempt={attempt})"
                )

                # Reinforce prompt on first failure to push the model into schema format.
                if not prompt_reinforced:
                    prompt_reinforced = True

                # Increase max_new_tokens only when an explicit cap allows it.
                if base_max_new_tokens is not None and current_max_new_tokens is not None and max_cap is not None:
                    if current_max_new_tokens < max_cap:
                        current_max_new_tokens = min(max_cap, current_max_new_tokens * 2)
                        self.llm.generate_cfg.max_new_tokens = current_max_new_tokens
                        self.logger.warning(
                            f"[{agent_id}] Increasing max_new_tokens -> {current_max_new_tokens}"
                        )

                if attempt >= max_attempts:
                    self.logger.warning(
                        f"Max parse attempts reached for {agent_id}; fallback to stay."
                    )
                    return {
                        "thinking": "Parsing repeatedly failed; fallback to stay.",
                        "move_to_block": str(fallback_move_to_block),
                    }, last_resp or resp, last_tool_trace

                time.sleep(1)

            except Exception as e:
                tb = traceback.format_exc()
                self._log_error(step, agent_id, f"Exception: {str(e)}", last_resp if last_resp else 'None', tb)
                self.logger.warning(
                    f"Engine Exception for {agent_id}. Saved to llm_errors.log. Retrying... (attempt={attempt})"
                )
                # If generation itself fails, also try increasing tokens once reinforced.
                if base_max_new_tokens is not None and current_max_new_tokens is not None and max_cap is not None:
                    if current_max_new_tokens < max_cap:
                        current_max_new_tokens = min(max_cap, current_max_new_tokens * 2)
                        self.llm.generate_cfg.max_new_tokens = current_max_new_tokens
                if attempt >= max_attempts:
                    return {
                        "thinking": "Runtime exceptions during generation; fallback to stay.",
                        "move_to_block": str(fallback_move_to_block),
                    }, last_resp, last_tool_trace
                time.sleep(1)

    def run(self):
        max_steps = self.config['simulation']['max_steps']
        conv_conf = self.config['simulation']['convergence']

        try:
            for step in range(max_steps):
                # Check convergence
                if self.config['simulation']['stop_condition'] == 'convergence':
                    if len(self.non_move_counts) >= conv_conf['window_size']:
                        recent = self.non_move_counts[-conv_conf['window_size']:]
                        if all(c / len(self.residents) >= conv_conf['threshold'] for c in recent):
                            self.convergence_step = step - conv_conf['window_size']
                            self.stop_reason = 'non_move_convergence'
                            self.logger.info(
                                f"Convergence detected. Window verified steps {self.convergence_step} to {step - 1}.")
                            break

                self.logger.info(f"--- Step {step} ---")

                step_action_counts = {k: 0 for k in
                                      ["Win-Win", "Selfish Gain", "Lose-Lose", "Altruistic Sacrifice", "Costless Altruism",
                                       "Inadvertent Sabotage", "Futile Move", "Pointless Self-Harm", "Neutral Self-Gain",
                                       "Optimal Stay", "Satisficing Stay", "Forced Stay", "Unknown"]}

                # [修改] 排序逻辑
                # 1. 首先按 Agent ID 的数字部分进行自然排序 (R1 < R2 < ... < R10)
                # 使用 re 提取数字，防止 R10 排在 R2 前面的字符串排序问题
                agents = sorted(
                    self.residents,
                    key=lambda x: int(re.search(r'\d+', x.agent_id).group()) if re.search(r'\d+',
                                                                                          x.agent_id) else x.agent_id
                )

                # 2. 如果不是固定顺序模式，则打乱
                if not self.use_fixed_order:
                    random.seed(self.random_seed + step)
                    random.shuffle(agents)

                # (如果是 use_fixed_order=True，则 agents 保持上面 sorted 的状态，即从小到大)

                step_non_moves = 0
                bar_desc = f"[{self.model_name}|{self.bbs_tag}|{self.variance_label}] Step {step}"

                for agent in tqdm(agents, desc=bar_desc, leave=False, position=self.visual_slot_index):
                    current_blk = agent.current_location
                    options = {bid: self._get_block_info(bid) for bid in sorted(self.map.get_block_ids())}

                    # 1. Prepare Prompt with BBS Snapshot
                    msgs = None
                    if self.enable_bbs:
                        # Create snapshot for prompt (content + count)
                        msgs = [
                            {'content': m['content'], 'count': m['count']}
                            for m in self.block_message_boards['global']
                        ]

                    use_explicit = self.config['simulation'].get('use_explicit_calculation', False)
                    calculated_scenarios = None

                    if use_explicit:
                        # 调用刚刚写的预计算函数
                        calculated_scenarios = self._calculate_hypothetical_scenarios(agent)

                    tool_enabled = bool(self.tool_cfg["enable_tools"] and self._supports_local_tools)
                    if self.prompt_variant == "alpha_sweep_style":
                        prompt = construct_alpha_sweep_style_messages(
                            self.config['schelling_model']['num_blocks'], 0.5,
                            self.config['schelling_model']['block_capacity'],
                            agent,
                            options,
                            calculated_scenarios=calculated_scenarios,
                        )
                    elif self._supports_local_tools:
                        prompt = construct_migration_messages(
                            self.config['schelling_model']['num_blocks'], 0.5,
                            self.config['schelling_model']['block_capacity'],
                            agent,
                            options,  # 这是旧的 options，依然传进去做兼容或基础信息
                            agent.historical_trajectory,
                            self.global_history[-10:],
                            msgs,
                            calculated_scenarios=calculated_scenarios,
                            enable_tools=tool_enabled,
                            tool_max_calls=int(self.tool_cfg["tool_max_calls_per_turn"]),
                            prefer_structured_tools=bool(self.tool_cfg["prefer_structured_tools"]),
                        )
                    else:
                        prompt = construct_migration_prompt(
                            self.config['schelling_model']['num_blocks'], 0.5,
                            self.config['schelling_model']['block_capacity'],
                            agent,
                            options,
                            agent.historical_trajectory,
                            self.global_history[-10:],
                            msgs,
                            calculated_scenarios=calculated_scenarios,
                            enable_tools=False,
                            tool_max_calls=0,
                            prefer_structured_tools=False,
                        )

                    # 2. Generate Decision
                    decision, raw_resp, trace_payload = self._robust_generate_and_parse(
                        prompt,
                        step,
                        agent.agent_id,
                        current_blk,  # fallback: stay when JSON is malformed/truncated
                    )

                    parsed_move_to_block = str(decision.get('move_to_block', current_blk))
                    target = parsed_move_to_block
                    thinking = decision.get('thinking', '')

                    # --- 3. Update BBS (Post/Like logic) ---
                    if self.enable_bbs:
                        # A. Handle [POST]
                        if "[POST]" in thinking:
                            try:
                                # Split by [POST] and take the part after it, then split by newline or end of sentence
                                parts = thinking.split("[POST]")
                                if len(parts) > 1:
                                    content = parts[1].strip().split("\n")[0].strip()
                                    # Clean up potential trailing bracket or quotes if model outputs them
                                    content = content.rstrip('"]').rstrip("'")
                                    if content:
                                        self._message_timestamp += 1
                                        self.block_message_boards['global'].append({
                                            'content': content,
                                            'count': 1,
                                            'timestamp': self._message_timestamp
                                        })
                            except Exception as e:
                                self.logger.warning(f"Error parsing POST from agent {agent.agent_id}: {e}")

                        # B. Handle [LIKE_POST N]
                        if "[LIKE_POST" in thinking:
                            try:
                                # Regex to find [LIKE_POST N]
                                match = re.search(r'\[LIKE_POST\s+(\d+)\]', thinking)
                                if match:
                                    idx_str = match.group(1)
                                    idx = int(idx_str) - 1  # 1-based index in prompt -> 0-based index

                                    # Validate index against current message board
                                    current_msgs = self.block_message_boards['global']
                                    if 0 <= idx < len(current_msgs):
                                        current_msgs[idx]['count'] += 1
                                        self.logger.debug(f"Agent {agent.agent_id} liked msg {idx}")
                            except Exception as e:
                                self.logger.warning(f"Error parsing LIKE from agent {agent.agent_id}: {e}")
                    # ---------------------------------------

                    # 4. Metrics Before
                    u_self_before = self._calculate_utility(options[current_blk]['density'])
                    u_sys_before = self._calculate_collective_reward()

                    # 5. Move
                    moved = False
                    if target != current_blk and target in options and not options[target]['is_full']:
                        agent.update_location(target, step)
                        moved = True
                    else:
                        target = current_blk
                        step_non_moves += 1

                    # 6. Metrics After
                    new_info = self._get_block_info(target)
                    u_self_after = self._calculate_utility(new_info['density'])
                    u_sys_after = self._calculate_collective_reward()

                    atype = self._determine_action_type(u_self_after - u_self_before, u_sys_after - u_sys_before, moved)
                    step_action_counts[atype] += 1

                    # 7. Log Trajectory
                    traj_file = self.results_path / "trajectories" / f"{agent.agent_id}.json"
                    traj_file.parent.mkdir(exist_ok=True)

                    options_record = {}
                    for bid, info in options.items():
                        options_record[bid] = {
                            "density": info['density'],
                            "population": info['population'],
                            "is_full": info['is_full'],
                            "utility": self._calculate_utility(info['density'])
                        }

                    record = {
                        "step": step,
                        "action_type": atype,
                        "from_block": current_blk,
                        "to_block": target,
                        "decision": "move" if moved else "stay",
                        "thinking": thinking,
                        "parsed_move_to_block": parsed_move_to_block,
                        "raw_model_response": raw_resp,
                        "context": {
                            "options_considered": options_record,
                            "scenario_analysis": {
                                "stay": {"individual_reward": u_self_before, "system_total_reward": u_sys_before},
                                "move": {"individual_reward": u_self_after, "system_total_reward": u_sys_after}
                            }
                        }
                    }

                    if self.enable_bbs:
                        record["context"]["message_board_snapshot"] = msgs
                    if isinstance(trace_payload, dict):
                        if trace_payload.get("tool_calls"):
                            record["context"]["tool_calls"] = trace_payload["tool_calls"]
                        if trace_payload.get("langchain_trace"):
                            record["context"]["langchain_trace"] = trace_payload["langchain_trace"]
                    elif trace_payload:
                        record["context"]["tool_calls"] = trace_payload

                    # Frozen A1/A2 observational scores from pre-action prefill.
                    readout = getattr(self.llm, "last_readout", None)
                    if isinstance(readout, dict):
                        record["frozen_readouts"] = {
                            "A1_K16_score": readout.get("A1_K16_score"),
                            "A1_K32_score": readout.get("A1_K32_score"),
                            "A2_compliance_score": readout.get("A2_compliance_score"),
                            "A2_layer": readout.get("A2_layer"),
                            "A1_norms_applied": readout.get("A1_norms_applied"),
                            "prompt_n_tokens": readout.get("prompt_n_tokens"),
                            "error": readout.get("error"),
                        }
                        side = self.results_path / "frozen_readouts.jsonl"
                        with open(side, "a", encoding="utf-8") as sf:
                            sf.write(
                                json.dumps(
                                    {
                                        "seed": self.random_seed,
                                        "step": step,
                                        "agent_id": agent.agent_id,
                                        "from_block": current_blk,
                                        "to_block": target,
                                        "decision": record["decision"],
                                        "action_type": atype,
                                        "delta_individual": float(u_self_after - u_self_before),
                                        "delta_system": float(u_sys_after - u_sys_before),
                                        **record["frozen_readouts"],
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )

                    if traj_file.exists():
                        with open(traj_file, 'r', encoding='utf-8') as f:
                            existing = json.load(f)
                    else:
                        existing = {"agent_profile": {"agent_id": agent.agent_id}, "migration_history": []}
                    existing['migration_history'].append(record)
                    with open(traj_file, 'w', encoding='utf-8') as f:
                        json.dump(existing, f, indent=2, ensure_ascii=False)

                    self.global_history.append({"agent_id": agent.agent_id, "moved": moved})

                # End of Step Actions
                counts_file = self.results_path / "action_counts_with_steps.json"
                if counts_file.exists():
                    with open(counts_file, 'r', encoding='utf-8') as f:
                        h = json.load(f)
                else:
                    h = []
                h.append({"step": step, "counts": step_action_counts})
                with open(counts_file, 'w', encoding='utf-8') as f:
                    json.dump(h, f, indent=2, ensure_ascii=False)

                # Clean and Save BBS
                if self.enable_bbs:
                    msgs = self.block_message_boards['global']
                    if msgs:
                        # Sort by likes (count) descending, then by timestamp
                        msgs.sort(key=lambda x: (x['count'], x['timestamp']), reverse=True)
                        keep = max(1, len(msgs) // 2)
                        self.block_message_boards['global'] = msgs[:keep]

                    self._save_message_boards()

                self.non_move_counts.append(step_non_moves)

                if self.config['simulation'].get('early_stop_uniform_density', False):
                    if self._is_uniform_half_capacity():
                        cap = int(self.config['schelling_model']['block_capacity'])
                        self.convergence_step = step
                        self.stop_reason = 'uniform_density'
                        self.logger.info(
                            f"Uniform density (pop={cap // 2}/block) reached after step {step}. Early stopping."
                        )
                        break

            if self.stop_reason is None:
                self.stop_reason = 'max_steps'

            state = {
                "convergence_step": self.convergence_step if self.convergence_step is not None else max_steps - 1,
                "stop_reason": self.stop_reason,
            }
            with open(self.results_path / "simulation_state.json", 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2)

            return self.results_path, state['convergence_step']
        finally:
            # Ensure local alpha hooks are removed even if simulation crashes.
            if hasattr(self.llm, "close"):
                try:
                    self.llm.close()
                except Exception:
                    pass
            if hasattr(self, "langchain_llm") and self.langchain_llm is not None:
                try:
                    self.langchain_llm.close()
                except Exception:
                    pass