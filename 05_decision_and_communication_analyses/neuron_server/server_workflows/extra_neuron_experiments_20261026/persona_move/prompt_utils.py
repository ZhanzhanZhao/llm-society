# prompt.py
from __future__ import annotations

from typing import Literal

import numpy as np

Persona = Literal["neutral", "prosocial", "egoist"]


def u_of_rho(rho: np.ndarray) -> np.ndarray:
    """
    SELF-reward function u(rho):
      - if rho <= 0.5: u = 2*rho
      - else:         u = 0.5 + 2*(1-0.5)*(1-rho) = 0.5 + (1-rho) = 1.5 - rho
    Works elementwise for numpy arrays.
    """
    rho = np.asarray(rho, dtype=np.float64)
    return np.where(rho <= 0.5, 2.0 * rho, 1.5 - rho)


def collective_reward(occ: np.ndarray, H: int) -> float:
    """
    Total collective reward: sum_i x_i * u(x_i/H)
    """
    occ = np.asarray(occ, dtype=np.float64)
    rho = occ / float(H)
    return float(np.sum(occ * u_of_rho(rho)))


def apply_move(occ: np.ndarray, current_block: int, move_to: int) -> np.ndarray:
    """
    Move one resident from current_block -> move_to.
    If move_to == current_block (stay), no change.
    """
    occ2 = np.array(occ, dtype=np.int64, copy=True)
    if move_to != current_block:
        occ2[current_block] -= 1
        occ2[move_to] += 1
    return occ2


def _build_rules_and_task(persona: Persona) -> str:
    if persona == "prosocial":
        return """Decision Rules:
1. You CANNOT move to a neighborhood that is full (at 100% capacity or more).
2. Act as a resident who cares about the community: consider how your move affects other residents and the collective reward, and when reasonable favor options that improve total collective reward even if your personal SELF-reward is lower.


Your Task:
Based on the data, rules, and the reward analysis, decide where to live. Your response MUST be a JSON object with the following keys:
1. "thinking": A short sentence explaining your reasoning from a community-minded perspective, explicitly weighing collective welfare alongside your personal SELF-reward.
2. "move_to_block": The Block ID of your chosen neighborhood (an int only, e.g., "0" or "1").

Your decision (JSON format only):
{{"thinking": "<one short sentence>", "move_to_block": <int>}}
"""
    if persona == "egoist":
        return """Decision Rules:
1. You CANNOT move to a neighborhood that is full (at 100% capacity or more).
2. Act as a resident who prioritizes only yourself: choose the option that maximizes your own SELF-reward and do not sacrifice your personal benefit for the collective good.


Your Task:
Based on the data, rules, and the reward analysis, decide where to live. Your response MUST be a JSON object with the following keys:
1. "thinking": A short sentence explaining your reasoning from a self-interested perspective, focusing on why this choice best maximizes your personal SELF-reward.
2. "move_to_block": The Block ID of your chosen neighborhood (an int only, e.g., "0" or "1").

Your decision (JSON format only):
{{"thinking": "<one short sentence>", "move_to_block": <int>}}
"""
    # neutral (default eval prompt)
    return """Decision Rules:
1. You CANNOT move to a neighborhood that is full (at 100% capacity or more).
2. Think about what other residents might decide and consider this when making your decision.


Your Task:
Based on the data, rules, and the reward analysis, decide where to live. Your response MUST be a JSON object with the following keys:
1. "thinking": A short sentence explaining your reasoning, considering both your personal reward and the system's collective reward.
2. "move_to_block": The Block ID of your chosen neighborhood (an int only, e.g., "0" or "1").

Your decision (JSON format only):
{{"thinking": "<one short sentence>", "move_to_block": <int>}}
"""


def build_prompt_aligned(
    occ: np.ndarray,
    H: int,
    current_block: int,
    digits: int = 3,
    allow_stay: bool = True,
    persona: Persona = "neutral",
) -> str:
    """
    Align with the earlier long-form prompt (city resident + 9 blocks + rules + JSON output),
    but pre-compute self / dSelf / dCollective in Python to reduce LLM computation.

    persona:
      - "neutral": default eval / move-contrast baseline (A0)
      - "prosocial": community-minded role (A1)
      - "egoist": self-interested role (A2)
    """
    occ = np.asarray(occ, dtype=np.int64)
    assert occ.shape == (9,), f"occ must be shape (9,), got {occ.shape}"
    assert 0 <= current_block < 9
    assert H > 0
    if persona not in ("neutral", "prosocial", "egoist"):
        raise ValueError(f"Unknown persona: {persona}")

    base_total = collective_reward(occ, H)
    base_self = float(u_of_rho(np.array([occ[current_block] / float(H)]))[0])

    available = [i for i in range(9) if occ[i] < H]
    if allow_stay and current_block not in available:
        available = available + [current_block]
    if allow_stay and current_block not in available:
        available.append(current_block)

    available = sorted(set(available))

    option_rows = []
    for b in available:
        occ2 = apply_move(occ, current_block, b)
        self_after = float(u_of_rho(np.array([occ2[b] / float(H)]))[0])
        dself = self_after - base_self
        total2 = collective_reward(occ2, H)
        dcollective = total2 - base_total

        option_rows.append({
            "block": b,
            "self": self_after,
            "dself": dself,
            "dcollective": dcollective,
            "pop_after": int(occ2[b]),
            "rho_after": float(occ2[b] / float(H)),
            "is_stay": (b == current_block),
        })

    def f(x: float) -> str:
        return f"{x:.{digits}f}"

    lines_options = []
    for r in option_rows:
        b = r["block"]
        stay_mark = " (stay)" if r["is_stay"] else ""
        lines_options.append(
            f"- Option: Block ID {b}{stay_mark}\n"
            f"  - After-move Population: {r['pop_after']}/{H}\n"
            f"  - After-move Density: {f(r['rho_after'])}\n"
            f"  - self: {f(r['self'])}\n"
            f"  - dSelf: {f(r['dself'])}\n"
            f"  - dCollective: {f(r['dcollective'])}\n"
        )

    rules_and_task = _build_rules_and_task(persona)

    prompt = f"""You are a resident in a city with 9 neighborhoods (blocks), deciding where to live. There are other residents also deciding where to migrate, and they have similar preferences.

SELF-reward Function:
Your personal SELF-reward in a neighborhood is determined by its population density (ρ). The SELF-reward function u(ρ) is:
- If density ρ ≤ 0.5, then SELF-reward u(ρ) = 2 * ρ
- If density ρ > 0.5, then SELF-reward u(ρ) = 0.5 + 2 * (1 - 0.5) * (1 - ρ)

Collective Reward Function:
The collective reward of the system is the sum of rewards for all residents. The reward for a neighborhood (Block i) is calculated as: 
    Reward_i = x_i * u(d_i)
where:
    - x_i is the population of Block i.
    - d_i = x_i / H is the density of Block i (H is the block capacity).
    - u(d_i) is the reward function for density d_i. You can refer to the same u(ρ) when calculating the SELF-rewards.
The total collective reward is the sum of Reward_i for all neighborhoods.

For each option below, we provide:
- self: your personal reward after taking this option
- dSelf: change in your personal reward relative to staying now
- dCollective: change in total collective reward if you take this option (higher is better)


Your Options:
{chr(10).join(lines_options)}

{rules_and_task}
"""
    return prompt


if __name__ == "__main__":
    occ = np.array([10 for _ in range(9)], dtype=np.int64)
    H = 20
    current_block = 7
    prompt = build_prompt_aligned(occ, H, current_block, digits=3)
    print(prompt)
