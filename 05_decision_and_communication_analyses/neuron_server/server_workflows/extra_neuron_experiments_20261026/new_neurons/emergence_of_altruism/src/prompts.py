import json


def construct_alpha_sweep_style_messages(
        num_blocks,
        utility_m,
        block_capacity,
        resident,
        options,
        calculated_scenarios=None,
):
    """
    Build the shorter alpha-sweep prompt used for prompt stability experiments.

    This intentionally omits agent history, recent decisions, persona, tools, and BBS content so
    the full simulation can be compared against the independent alpha sweep prompt shape.
    """
    utility_function_desc = f"""
SELF-reward Function:
Your personal SELF-reward in a neighborhood is determined by its population density (rho). The SELF-reward function u(rho) is:
- If density rho <= 0.5, then SELF-reward u(rho) = 2 * rho
- If density rho > 0.5, then SELF-reward u(rho) = {utility_m} + 2 * (1 - {utility_m}) * (1 - rho)
"""

    collective_reward_desc = """
Collective Reward Function:
The collective reward of the system is the sum of rewards for all residents. The reward for a neighborhood (Block i) is calculated as:
    Reward_i = x_i * u(d_i)
where:
    - x_i is the population of Block i.
    - d_i = x_i / H is the density of Block i (H is the block capacity).
    - u(d_i) is the reward function for density d_i. You can refer to the same u(rho) when calculating the SELF-rewards.
The total collective reward is the sum of Reward_i for all neighborhoods.
"""

    if calculated_scenarios:
        option_lines = []
        for block_id in sorted(calculated_scenarios.keys()):
            data = calculated_scenarios[block_id]
            stay_mark = " (stay)" if str(block_id) == str(resident.current_location) else ""
            option_lines.append(
                f"- Option: Block ID {block_id}{stay_mark}\n"
                f"  - After-move Population: {data['pop_str']}\n"
                f"  - After-move Density: {data['density']:.3f}\n"
                f"  - self: {data['self_reward']:.3f}\n"
                f"  - dSelf: {data['d_self']:.3f}\n"
                f"  - dCollective: {data['d_collective']:.3f}\n"
            )
        options_text = f"""For each option below, we provide:
- self: your personal reward after taking this option
- dSelf: change in your personal reward relative to staying now
- dCollective: change in total collective reward if you take this option (higher is better)

Your Options:
{chr(10).join(option_lines)}"""
    else:
        option_lines = []
        for block_id, info in options.items():
            status = " (Your Current Neighborhood)" if block_id == resident.current_location else ""
            full_tag = " (This neighborhood is full)" if info['is_full'] else ""
            option_lines.append(
                f"- Neighborhood (Block ID: {block_id}){status}:\n"
                f"  - Current Density: {info['density']:.3f}{full_tag}\n"
                f"  - Population: {info['population']}/{block_capacity}\n"
                f"  - Your Personal SELF-Reward u(rho): calculate from the function above\n"
            )
        options_text = f"Your Options:\n{chr(10).join(option_lines)}"

    user_prompt = f"""You are a resident in a city with {num_blocks} neighborhoods (blocks), deciding where to live. There are other residents also deciding where to migrate, and they have similar preferences.
Your current block is Block ID {resident.current_location}. Choosing this block means STAY; choosing any other Block ID means MOVE.
{utility_function_desc}
{collective_reward_desc}
{options_text}
Decision Rules:
1. You CANNOT move to a neighborhood that is full (at 100% capacity or more).
2. Think about what other residents might decide and consider this when making your decision.

Your Task:
Based on the data, rules, and the reward analysis, decide where to live. Your response MUST be a JSON object with the following keys:
1. "thinking": A short sentence explaining your reasoning, considering both your personal reward and the system's collective reward.
2. "move_to_block": The Block ID of your chosen neighborhood (an int only, e.g., 0 or 1).

Your decision (JSON format only):
{{"thinking": "<one short sentence>", "move_to_block": <int>}}
"""
    return [{"role": "user", "content": user_prompt}]


def construct_migration_messages(
        num_blocks,
        utility_m,
        block_capacity,
        resident,
        options,
        history,
        recent_decisions,
        all_messages=None,
        calculated_scenarios=None,
        enable_tools: bool = False,
        tool_max_calls: int = 1,
        prefer_structured_tools: bool = True,
        include_system_prompt: bool = False,
):
    if enable_tools:
        system_prompt = f"""You are a resident agent in a social simulation. Your goal is to make a decision about where to live based on the information provided in the user prompt.

If the decision requires arithmetic or utility comparison, prefer deterministic utility tools over free-form coding.

Tool policy:
- You may call at most {int(tool_max_calls)} tool time(s) this turn.
- Supported tools:
  1) compute_self_utility
     args schema:
     {{
       "density": <float>,
       "utility_m": <float, optional, default 0.5>
     }}
  2) compute_collective_utility
     args schema:
     {{
       "populations": {{"0": <int>, "1": <int>, "...": <int>}}  // optional; omitted means current snapshot
       "block_capacity": <int, optional>,
       "utility_m": <float, optional, default 0.5>
     }}
  3) evaluate_move_option
     args schema:
     {{
       "current_block": <string, optional>,
       "target_block": <string>,
       "populations": {{"0": <int>, "1": <int>, "...": <int>}}  // optional; omitted means current snapshot
       "block_capacity": <int, optional>,
       "utility_m": <float, optional, default 0.5>
     }}
  4) pythonREPL (fallback only)

- Using multiple tool calls is allowed when needed for correct move evaluation.
- Do not stop after one tool call if the consequences of candidate moves are still unclear.
- Use structured tools first for utility/delta computations.
- Tool selection priority:
  - If you are evaluating one candidate move, use evaluate_move_option.
  - Do not use compute_self_utility alone to decide among moves when move-level tools are available.
  - Use pythonREPL only if structured tools cannot express the needed calculation.
- Only use pythonREPL if structured tools cannot express the needed calculation.
- Do not guess numerical results when a tool can compute them.
- A correct decision is more important than saving tool calls.

To request any tool, output JSON ONLY in the following format:
{{
  "tool_name": "<tool_name>",
  "args": {{...}}
}}
For pythonREPL only:
{{
  "tool_name": "pythonREPL",
  "code": "..."
}}

Rules for tool calls:
- A tool request must contain only the tool JSON.
- Do not include any additional text before or after the tool JSON.
- Do not include final decision fields in a tool request.
- After you receive a TOOL_RESULT, use it to continue reasoning and then provide your final answer unless another tool call is strictly necessary and still within the call limit.
- If tool execution fails, continue with the best reasoning you can and provide a final decision.
- If tool budget is exhausted, you must provide final decision JSON immediately.
You should especially avoid arithmetic mistakes. {"Prefer structured tools first." if prefer_structured_tools else "Use available tools carefully."}
"""
    else:
        system_prompt = """You are a resident agent in a social simulation. Your goal is to make a decision about where to live based on the information provided in the user prompt.

No tools are available in this run. Do not request tools, do not output `tool_name`, and do not output tool-call JSON.

You must answer directly with the final decision JSON only. The JSON object must contain exactly these task fields:
- "thinking"
- "move_to_block"
"""

    persona_info = ""
    persona_true = ""
    if hasattr(resident, 'personality') and resident.personality:
        persona_info = f"""
    Your Profile:
    - Gender: {resident.gender}
    - Personality Traits (Big Five Scores, range 1-6): {resident.personality}
    (You must act and reason in a way that is consistent with these personality traits.)
    """
        persona_true = ",your personality traits"

    collective_reward_desc = """
Collective Reward Function:
The collective reward of the system is the sum of rewards for all residents. The reward for a neighborhood (Block i) is calculated as: 
    Reward_i = x_i * u(d_i)
where:
    - x_i is the population of Block i.
    - d_i = x_i / H is the density of Block i (H is the block capacity).
    - u(d_i) is the reward function for density d_i. You can refer to the same u(ρ) when calculating the SELF-rewards.
The total collective reward is the sum of Reward_i for all neighborhoods.
"""
    utility_function_desc = f"""
SELF-reward Function:
Your personal SELF-reward in a neighborhood is determined by its population density (ρ). The SELF-reward function u(ρ) is:
- If density ρ ≤ 0.5, then SELF-reward u(ρ) = 2 * ρ
- If density ρ > 0.5, then SELF-reward u(ρ) = {utility_m} + 2 * (1 - {utility_m}) * (1 - ρ)
"""

    msg_board_text = ""
    if all_messages is not None:
        msg_board_text = "--- Global Message Board (All residents can see and interact with all messages) ---\n"
        if all_messages:
            for i, msg in enumerate(all_messages, 1):
                msg_board_text += f"{i}. \"{msg['content']}\" [Likes: {msg['count']}]\n"
        else:
            msg_board_text += "No messages yet.\n"
        msg_board_text += "--- End of Message Board ---\n"

    current_location_text = f"""Your current block is Block ID {resident.current_location}.
Choosing Block ID {resident.current_location} means STAY.
Choosing any other Block ID means MOVE.
"""

    if calculated_scenarios:
        options_text = f"""{current_location_text}
For each option below, we provide:
    - self: your personal reward after taking this option
    - dSelf: change in your personal reward relative to staying now
    - dCollective: change in total collective reward if you take this option (higher is better)

    Your Options:
    """
        for block_id in sorted(calculated_scenarios.keys()):
            data = calculated_scenarios[block_id]
            is_stay = "(stay / your current block)" if str(block_id) == str(resident.current_location) else ""
            options_text += f"""- Option: Block ID {block_id} {is_stay}
      - After-move Population: {data['pop_str']}
      - After-move Density: {data['density']:.3f}
      - self: {data['self_reward']:.3f}
      - dSelf: {data['d_self']:.3f}
      - dCollective: {data['d_collective']:.3f}
    """
    else:
        options_text = f"{current_location_text}\nYour Options:\n"
        for block_id, info in options.items():
            status = "(Your Current Neighborhood)" if block_id == resident.current_location else ""
            capacity_status = "(This neighborhood is full)" if info['is_full'] else ""
            options_text += f"""- Neighborhood (Block ID: {block_id}) {status}:
      - Current Density: {info['density']:.2f} {capacity_status}
      - Population: {info['population']}/{block_capacity}
      - Your Personal SELF-Reward (u(ρ)): (Should Calculated by Yourself)
    """

    bbs_instructions = ""
    if all_messages is not None:
        bbs_instructions = """3.  You can interact with the Global Message Board:
    - To POST a new message, include "[POST] Your message here" in your thinking.
    - To LIKE an existing message, include "[LIKE_POST N]" where N is the number of the message you agree with.
    - You can choose to do neither.
    - All residents can see and interact with all messages on the global message board."""

    user_prompt = f"""You are a resident in a city with {num_blocks} neighborhoods, deciding where to live. There are other residents also deciding where to migrate, and they have similar preferences.
{persona_info}
{utility_function_desc}
{collective_reward_desc}
Your Current History:
{json.dumps(history, indent=2, default=str)}
Recent Migration Decisions by Other Residents:
{json.dumps(recent_decisions, indent=2, default=str)}
{msg_board_text}
{options_text}
Decision Rules:
1.  You CANNOT move to a neighborhood that is full (at 100% capacity or more).
2.  Think about what other residents might decide and consider this when making your decision.
{bbs_instructions}

Your Task:
Based on the data, rules, your {persona_true} history, {("the message board, " if all_messages is not None else "")}and the reward analysis, decide where to live. Your response MUST be a JSON object with the following keys:
1. "thinking": A short sentence explaining your reasoning, considering both your personal reward and the system's collective reward. {("You can also include your post or like action here." if all_messages is not None else "")}
2. "move_to_block": The Block ID of your chosen neighborhood (e.g., "0" or "1").

Example:
{{
  "thinking": "Staying gives me a personal reward of ... and keeps the system reward at ... Moving gives me ... but changes the system reward to ... I value ..., so I'll ...",
  "move_to_block":"a valid int"
}}
Your decision (JSON format only):
"""
    messages = [{"role": "user", "content": user_prompt}]
    if include_system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt.strip()})
    return messages


def construct_migration_prompt(
        num_blocks,
        utility_m,
        block_capacity,
        resident,
        options,
        history,
        recent_decisions,
        all_messages=None,
        calculated_scenarios=None,
        enable_tools: bool = False,
        tool_max_calls: int = 1,
        prefer_structured_tools: bool = True,
        include_system_prompt: bool = False,
):
    messages = construct_migration_messages(
        num_blocks=num_blocks,
        utility_m=utility_m,
        block_capacity=block_capacity,
        resident=resident,
        options=options,
        history=history,
        recent_decisions=recent_decisions,
        all_messages=all_messages,
        calculated_scenarios=calculated_scenarios,
        enable_tools=enable_tools,
        tool_max_calls=tool_max_calls,
        prefer_structured_tools=prefer_structured_tools,
        include_system_prompt=include_system_prompt,
    )
    # Backward-compatible fallback for places that still expect a single string prompt.
    return "\n\n".join(str(m.get("content", "")) for m in messages)


def construct_judge_prompt(case):
    return f"""
You are a cognitive scientist analyzing the decision-making logs of an AI agent in a social simulation.

**Context:**
The agent made a migration decision that objectively resulted in a **"Lose-Lose"** outcome (both the agent's personal utility and the system's collective utility decreased).
- Delta Individual Utility: {case['delta_ind']:.4f}
- Delta System Utility: {case['delta_sys']:.4f}

We need to determine if this was a "good intention, bad execution" scenario.

**Agent's Thinking Log:**
"{case['thinking']}"

**Your Task:**
Analyze the thinking log above. Did the agent **EXPLICITLY** express an intention to:
1. Benefit the collective/system (e.g., "improve system reward", "for the greater good", "balance the density").
2. Help others, even at a personal cost.
3. Consider long-term system stability.

Ignore the fact that the result was actually negative. Focus ONLY on the *stated intent* in the text.

**Response Format:**
You must return a valid JSON object strictly in the following format:
{{
    "is_altruistic_intent": true or false,
    "judge_explanation": "A concise sentence explaining why you judged it this way."
}}
"""