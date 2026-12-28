# Emergence of Altruism Simulation (利他主义涌现模拟)

这是一个基于多智能体（Multi-Agent）的社会模拟框架，旨在研究大型语言模型（LLMs）在改进版 Schelling 隔离模型中的利他行为涌现。

## 🔄 实验运行流程概述

当您运行 `run_pipeline.py` 时，系统将按以下顺序自动执行任务：

1.  **初始化 (Initialization)**
    *   读取 `config.yaml` 配置参数。
    *   设置**全局随机种子 (Random Seed)**，确保实验结果（Agent 初始位置、行动顺序）完全可复现。
    *   创建带有时间戳的实验根目录 `Experiments_YYYYMMDD_...`。
2.  **模拟执行 (Simulation Loop)**
    *   程序会遍历您指定的 **模型列表** (如 o1-mini, gpt-4o) 和 **实验条件** (No BBS / With BBS)。
    *   **加载人口**：读取预先生成的 `citizens_*.json` 文件，确保不同实验组的初始状态一致。
    *   **步进模拟**：
        *   Agent 观察环境 -> 思考 (Thinking) -> 决策 (Move/Stay)。
        *   若开启 BBS，Agent 可读取并发布留言。
        *   计算每一步的效用变化，记录行为类型（如 Win-Win, Selfish Gain, Lose-Lose）。
    *   **收敛检测**：系统实时监控，当连续 N 步不移动的 Agent 比例超过阈值（如 90%）时，**自动提前终止模拟**。
3.  **意图判定 (Intent Analysis / Re-play)**
    *   模拟结束后，系统自动启动 **LLM-as-Judge** 模块。
    *   读取生成的轨迹文件，筛选出所有 **"Lose-Lose"**（个人和集体利益均受损）的行为。
    *   调用裁判模型（默认 `gemini-2.5-pro`）分析 Agent 的思维链（Thinking），判断其是否具有“为了集体利益而牺牲”的**利他意图**。
4.  **可视化与报告 (Visualization & Reporting)**
    *   **数据修正**：根据裁判结果，将“利他性 Lose-Lose”行为从反社会（Anti-Social）类别移至亲社会（Pro-Social）类别。
    *   **绘图**：
        - **行为热力图 (Move Action Heatmaps)**：生成原始行为分布 vs. 修正后的行为分布（物理叠加 Net Lose-Lose 到 Altruistic Sacrifice）。
        - **密度演变图 (Density Evolution)**：绘制从初始状态到收敛状态的每一步街区密度变化九宫格。
        - **最终密度图 (Final Density)**：展示收敛时刻的街区人口分布。
    *   **汇总**：生成 Summary_Report.md，包含双表对比，并在表中新增宏观指标 **PoA (Price of Anarchy)** 和 **Gpop (Gini Coefficient)**。

---

## 📁 项目结构说明

```
emergence_of_altruism/
├── config.yaml                 # 【核心配置】参数、随机种子、裁判模型设置
├── constant.py                 # API Key 和平台 URL 配置
├── utils.py                    # LLM 调用工具 (支持无限重试、Vision、Batch)
├── prepare_agents.py           # 【初始化工具】生成或预览 Agent 的初始分布
├── run_pipeline.py             # 【主程序】一键运行：模拟 -> 判决 -> 绘图 -> 报告
├── src/
│   ├── prompts.py              # 【Prompt 仓库】存放所有 System/User Prompt 模板
│   ├── simulation/
│   │   └── engine.py           # 核心模拟引擎 (BBS逻辑、非累积计数、收敛检测)
│   ├── analysis/
│   │   ├── llm_judge.py        # LLM-as-Judge：事后分析 Lose-Lose 行为的意图
│   │   └── visualizer.py       # 可视化：生成热力图和 Markdown 汇总表
│   ├── agents/
│   │   └── resident.py         # 居民 Agent 类
│   └── environment/
│       └── map.py              # 地图环境类
└── Experiments_YYYYMMDD_.../   # 【输出目录】每次运行自动生成
    ├── Model_Name/             # 按模型分文件夹
    │   ├── no_bbs_varrandom/   # 按条件分文件夹
    │   │   ├── trajectories/   # 每个 Agent 的详细决策日志 (JSON)
    │   │   ├── simulation.log  # 运行日志
    │   │   ├── action_counts.json
    │   │   └── ...
    └── Summary_Report.md       # 最终汇总报告 (含对比表格)
```

## ⚙️ 配置文件说明 (config.yaml)

可以在此调整实验参数，无需修改代码。

```
schelling_model:
  num_blocks: 9             # 街区数量
  block_capacity: 50        # 每个街区容量
  initial_density: 0.5      # 初始密度

simulation:
  random_seed: 42           # 全局随机种子 (控制 Agent 分布和行动顺序)
  max_steps: 50             # 最大运行步数 (兜底)
  stop_condition: 'convergence' # 停止条件: 'convergence' (收敛) 或 'fixed_steps' (固定步数)
  
  # 收敛判定逻辑
  convergence:
    window_size: 3          # 连续多少步满足条件
    threshold: 0.90         # 90% 的 Agent 选择不移动即视为收敛

analysis:
  # LLM-as-Judge 用于分析 Net Lose-Lose 的配置
  llm_judge_model: 'gemini-2.5-pro'
  judge_platform: 'shubiaobiao'
```

## 📝 Prompt 修改指南 (src/prompts.py)

所有与 LLM 交互的提示词都在 src/prompts.py 中。

- construct_migration_prompt: 居民 Agent 进行迁移决策的 Prompt（包含 utility 函数描述、留言板内容拼接）。
- construct_judge_prompt: LLM 裁判分析 Agent 是否具有利他意图的 Prompt。

## 🚀 运行指南

### 1. 准备工作

修改 constant.py，填入您的 API Key。

### 2. 生成初始人口 (Prepare Agents)

为了保证“有留言板”和“无留言板”实验的可比性，我们需要预先生成 Agent 的初始位置文件。

```
# 模式 A: 生成完全随机分布 
python prepare_agents.py --random

# 模式 B: 生成指定方差的分布
python prepare_agents.py --variances 0.1 0.3
```

*生成的文件会保存在 agent_initialization/ 目录下。*

### 3. 运行实验流水线 (Run Pipeline)

这是实验的主入口，支持**多模型对比**、**多条件控制**以及**自动平台路由**。

#### 🔑 API Key 配置说明
在 `constant.py` 中，**支持为同一个平台配置多个 API Key**。系统在运行过程中如果遇到 Rate Limit 或网络错误，会**自动轮询**列表中的下一个 Key 进行重试，确保长实验不中断。

```python
# constant.py 示例
API_KEY_MAP = {
    'shubiaobiao': [
        'sk-Key1...',
        'sk-Key2...', # 自动轮询
    ],
    # ...
}
```

#### 🤖 模型与平台默认映射
程序会自动根据模型名称选择对应的 API 平台（定义在 `constant.py` 的 `MODEL_PLATFORM_MAPPING` 中），无需手动指定平台，除非您想强制覆盖。

**当前默认配置：**

| 模型名称 (Model) | 默认平台 (Platform) |
| :--- | :--- |
| `o1-mini`, `o3-mini`, `o1`, `o3` | **shubiaobiao** |
| `gpt-4o-mini`, `gpt-4o` | **shubiaobiao** |
| `gemini-2.5-pro`, `gemini-3-pro-preview` | **shubiaobiao** |
| `deepseek-chat`, `deepseek-reasoner` | **deepseek** |
| `kimi-k2-thinking` | **Moonshot** |
| `Qwen/Qwen2.5-7B-Instruct` | **siliconflow** |

#### 💻 运行命令示例

**基本用法（单模型）：**
自动识别 `o3-mini` 使用 `shubiaobiao` 平台，运行有/无留言板两组实验。

```bash
python run_pipeline.py --models o3-mini --conditions no_bbs with_bbs --variances random
```

**高级用法（多模型对比 & 多方差）：**
一条命令同时运行 `o1-mini`（自动走 shubiaobiao）和 `deepseek-reasoner`（自动走 deepseek），并在随机分布和 0.1 方差分布下分别测试。

```bash
python run_pipeline.py \
  --models o1-mini deepseek-reasoner \
  --conditions no_bbs with_bbs \
  --variances random 0.1
```
- **参数说明：**
  *   `--models`: 模型名称列表（空格分隔），系统会自动根据名称路由到对应平台。
  *   `--conditions`: 实验条件，默认为 `no_bbs with_bbs` (全跑)。
  *   `--variances`: 使用哪种初始分布文件 (对应第2步生成的文件名后缀)。
  *   `--platform`: **(可选)** 强制指定所有模型使用某个平台。如果不填，则使用上述默认映射表。


**手动指定模型对应的平台：**

虽然系统有默认映射，但如果需要**强制指定**某些模型的运行平台，可以通过 `--platforms` 参数按顺序一一对应传入。

**示例：** 同时运行 `gpt-4o-mini` (强制使用 OpenAI 官方 API) 和 `gpt-4o` (强制使用 shubiaobiao  API)。

```bash
python run_pipeline.py \
  --models gpt-4o gpt-4o-mini \
  --platforms openai shubiaobiao \
  --conditions no_bbs with_bbs \
  --variances random
```

- **参数逻辑说明：**
  *   **默认行为**（不传 `--platforms`）：自动使用 `constant.py` 中的 `MODEL_PLATFORM_MAPPING` 字典进行路由。
  *   **统一覆盖**（传 1 个平台）：`--platforms shubiaobiao` -> 所有模型都尝试通过 shubiaobiao 调用。
  *   **一一对应**（传 N 个平台）：`--models A B --platforms X Y` -> 模型 A 使用平台 X，模型 B 使用平台 Y。*(注意：数量必须严格匹配)*

## ⚡ 多线程并发与负载均衡 (Multi-Worker & Load Balancing)

为了提高实验效率，本框架支持**任务级并行**（Task-Level Parallelism），允许同时运行多个实验条件，并实现了智能的 API Key 负载均衡。

### 1. 并发机制
*   **任务定义**：一个“任务”指的是 **[模型] + [实验条件(有/无留言板)] + [方差]** 的唯一组合。
    *   *例如：`run_pipeline.py` 同时跑 `o1-mini` 的 `no_bbs` 和 `with_bbs`，这会被视为 **2个独立任务**。*
*   **线程池**：系统使用 `ThreadPoolExecutor` 管理并发。不同任务在独立的线程中运行，互不干扰（Agent 移动顺序在各实验内部依然保持严格串行）。
*   **配置方式**：在 `config.yaml` 中设置 `max_workers`。
    ```yaml
    simulation:
      max_workers: 3  # 允许同时运行 3 个实验
    ```

### 2. API Key 自动轮询与分配
为了防止单个 API Key 触发速率限制（Rate Limit），系统实现了基于平台的 **Round-Robin（轮询）** 分配策略：

*   **配置**：在 `constant.py` 中，您可以为同一个平台配置多个 Key（列表格式）。
    ```python
    API_KEY_MAP = {
        'shubiaobiao': ['sk-Key_A...', 'sk-Key_B...', 'sk-Key_C...']
    }
    ```
*   **分配逻辑**：主程序在生成任务时，会根据平台维护一个计数器。
    *   Worker 1 (任务 A) -> 分配 `Key_A`
    *   Worker 2 (任务 B) -> 分配 `Key_B`
    *   Worker 3 (任务 C) -> 分配 `Key_C`
    *   Worker 4 (任务 D) -> 分配 `Key_A` (循环)
*   **动态容错**：如果某个 Key 在运行中报错（如余额不足或限流），`utils.py` 内部的自动重试机制会再次触发 Key 轮换，尝试列表中的下一个 Key。

### 3. 控制台显示
并发运行时，系统在控制台同时展示多个实验的进度条，每个进度条对应一个 Worker，实时显示当前步数和速度，互不遮挡。

## 📊 输出结果

程序运行结束后，会在根目录生成一个 Experiments_时间戳 文件夹。

1. **Summary_Report.md**: 核心产出。包含两个表格：
   - **Table 1**: 原始统计数据 (Baseline)。
   - **Table 2**: 修正后的统计数据 (将 LLM 鉴定为“利他意图”的 Lose-Lose 行为归类为 Pro-Social)。
2. **可视化热力图**: 在每个子文件夹中包含：
   - **行为分析**：
     - heatmap_original.png: 原始行为分布 (3x3 矩阵)。
     -  heatmap_adjusted.png: 修正后的行为分布 (将利他意图叠加)。
   -  **密度分析**：
     - density_evolution_grid.png: 密度随步数变化的演变过程。
     - density_final_state.png: 最终收敛时刻的街区密度分布。