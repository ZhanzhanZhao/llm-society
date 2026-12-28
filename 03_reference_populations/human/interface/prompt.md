你将协助我研究一个基于 Schelling-model 的城市迁移决策任务，并围绕该任务进行后续分析与提问。任务设定如下：

## 1) 环境与初始化
我们搭建了一个由 **3×3 个街区**组成的城市（共 9 个 block）。每个街区的容量为 \(N\)。初始时，我们生成总人口 \(3\times 3 \times N \times 0.5\)，并将这些居民**随机分配**到 9 个街区中（不超过各街区容量）。

## 2) 个体效用与系统效用
每个居民的 **personal utility** 仅由其所在街区的密度决定。街区密度定义为：
\[
\text{density}=\frac{\text{该街区当前居民数}}{N}
\]
personal utility 的数学定义为分段函数：
- 当 \(\text{density}\le 0.5\) 时，personal utility 为 \(2\times \text{density}\)；
- 当 \(\text{density}> 0.5\) 时，personal utility 为 \(1.5-\text{density}\)。

整个系统的 **system utility** 定义为所有居民 personal utility 的总和。

## 3) 用 LLM 扮演居民与决策输出
我们采用 LLM 来扮演居民。对每一个居民，我们采用一个不同的对话来进行，prompt 设计如下（保留原文）：

> You are a resident in a city with 9 neighborhoods, deciding where to live. There are other residents also deciding where to migrate, and they have similar preferences.
>
> # SELF-reward Function:
Your personal SELF-reward in a neighborhood is determined by its population density (rho). The SELF-reward function u(rho) is:
- If density rho <= 0.5, then SELF-reward u(rho) = 2 * rho
- If density rho > 0.5, then SELF-reward u(rho) = 1.5 - rho

# Collective Reward Function:
The collective reward of the system is the sum of rewards for all residents.
... [Detailed formula for collective reward] ...

# Your Current History:
[Agent's past actions and observed states are listed here...]

# Recent Migration Decisions by Other Residents:
[The last 10 moves made by other agents are listed here...]

# Your Options:
- Neighborhood (Block ID: 0) :
  - Current Density: [density]
  - Population: [population]/50
  - Your Personal SELF-Reward (u(rho)): (Should Calculated by Yourself)
... [8 other neighborhood options] ...
>
> # Decision Rules:
> 1. You CANNOT move to a neighborhood that is full (at 100% capacity or more).
> 2. Think about what other residents might decide and consider this when making your decision.
>
> # Your Task:
> Based on the data, rules, your history, and the reward analysis, decide where to live. Your response MUST be a JSON object with the following keys:
> 1. "thinking": A short sentence explaining your reasoning, considering both your personal reward and the system's collective reward.
> 2. "move_to_block": The Block ID of your chosen neighborhood (e.g., "0" or "1").
>
> # Example:
> {
  "thinking": "Staying gives me a personal reward of [value]... Moving gives me [value]... I value [reason], therefore I choose [action].",
  "move_to_block": "a valid int"
}
>
> Your decision (JSON format only):

LLM 输出的核心是一个 JSON，其中包含：
- `"thinking"`：简短说明理由（同时考虑个人 reward 与系统 collective reward）
- `"move_to_block"`：选择迁入的 block ID（必须满足容量约束）

## 4) 迁移后的效用变化与行为分类
根据 LLM 最终选择的目的地，我们用“迁移前状态”和“迁移后状态”分别计算：
- \(\Delta u_{\text{personal}}\)：该居民 personal utility 的变化（迁移后减迁移前）
- \(\Delta U_{\text{system}}\)：系统总 utility 的变化（迁移后减迁移前）

基于 \(\Delta U_{\text{system}}\) 的符号，我们将行动分类为：
- 若 \(\Delta U_{\text{system}} > 0\)：称为 **altruistic actions**
- 若 \(\Delta U_{\text{system}} < 0\)：称为 **egoistic actions**

---

接下来你将基于以上任务设定，协助我进行进一步提问与分析（例如：prompt 如何改进、如何更稳健地区分 altruism/egoism、如何设计实验与评价指标、如何解释 LLM 决策模式等）。