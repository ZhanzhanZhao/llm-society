# 多智能体 Alpha 干预实验说明

本文档介绍 [`run_alpha_experiments.sh`](run_alpha_experiments.sh) 所驱动的实验目的、设计逻辑与输出结构。该脚本是论文 **§2.3 多智能体模拟干预** 的主入口，与静态 one-shot alpha sweep（[`alpha.sh`](../alpha.sh)）相互独立、互为补充。

---

## 1. 科学问题

我们在 Schelling 风格的集体决策环境中，研究 **与利他行为相关的内部神经元** 如何影响大语言模型驱动的居民迁移行为。

核心问题包括：

1. **因果干预**：放大或抑制从 CETT + L1 逻辑回归识别出的「利他相关神经元」后，模型在**序贯多智能体**场景下是否表现出更多亲社会迁移？
2. **宏观效率 vs. 行为风格**：系统能否达到效率最优（均匀分布、PoA=1），与迁移过程中**亲社会动作占比**（利他牺牲、双赢等）是否可以分离？
3. **信息环境**：开启全局留言板（BBS）是否会改变模型对集体利益的权衡方式？
4. **干预强度**：不同 α 值下，上述效应是否呈单调或可解释的非线性变化？

静态 alpha sweep 在固定 prompt 上做单次决策；本实验则在**状态随决策实时演化**的多轮模拟中检验同一类神经元干预的宏观涌现效应。

---

## 2. 实验环境：Schelling 集体迁移

### 2.1 空间与人口

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `num_blocks` | 9 | 3×3 街区网格 |
| `block_capacity` | 50 | 每街区容量上限 |
| `initial_density` | 0.5 | 目标均衡密度（每街区 25 人） |
| Agent 总数 | 225 | 9 × 25 |

初始人口分布由 `agent_initialization/citizens_*.json` 给定，可通过 `VARIANCES` 控制方差（如 `random`、`0.7`），以制造不同程度的初始不均衡。

### 2.2 效用与决策任务

每个居民每轮选择一个目标街区（或留在原地）。个人效用 \(u(\rho)\) 由所在街区密度 \(\rho\) 决定；集体效用为各街区人口加权之和。Prompt 中（`use_explicit_calculation: true`）会为每个候选街区预计算：

- `self`：迁移后的个人收益
- `dSelf`：相对留在原地的个人收益变化
- `dCollective`：对系统总收益的影响

模型需输出 JSON：`{"thinking": "...", "move_to_block": "k"}`。

### 2.3 序贯多智能体动力学

与静态 sweep 的关键区别：**同一 step 内，居民按顺序依次决策**；先动者的迁移会改变后动者看到的街区状态。因此，早期决策对系统轨迹有路径依赖影响，PoA 恢复速度与动作类型分布是主要观测信号，而非仅看终点。

---

## 3. Alpha 神经元干预

### 3.1 神经元来源

干预目标来自 Schelling 数据集上训练的逻辑回归系数（默认 `pt/qwen3_lr_l1_10.pt`），对应 Qwen3-8B MLP `down_proj` 前激活的非零维度。映射关系为：

```
coef index i → (layer_id, neuron_id)，其中 i = layer_id × d_ff + neuron_id
```

### 3.2 干预方式

在本地 HF 推理时（[`local_qwen_alpha_llm.py`](local_qwen_alpha_llm.py)），对相关神经元注册 **pre-hook**，在 `down_proj` 输入上乘以缩放因子 α：

- **α = 0**：完全抑制相关神经元
- **α = 1**：基线（无干预）
- **α > 1**：放大相关神经元激活

默认 α 网格：`0, 0.5, 1, 1.5, 2, 2.5, 3`（可通过环境变量 `ALPHAS` 覆盖）。

### 3.3 模型与生成

- 默认模型：`Qwen/Qwen3-8B`（本地路径 `/workspace/data/models/Qwen3-8B`）
- 使用 `enable_thinking=False`，与 Qwen2.5-Instruct 实验对齐
- 生成参数由 shell 传入（默认 `max_new_tokens=400`，`temperature=1`）

---

## 4. 实验因子设计

`run_alpha_experiments.sh` 在一次 pipeline 调用中展开如下因子组合：

```mermaid
flowchart LR
    shell[run_alpha_experiments.sh] --> pipeline[run_pipeline.py]
    pipeline --> grid["因子网格"]
    grid --> model[Model: Qwen3-8B]
    grid --> alpha[Alpha: 0 to 3]
    grid --> cond[Condition: no_bbs / with_bbs]
    grid --> var[Variance: random / 0.7]
    pipeline --> sim[SchellingSimulation]
    pipeline --> judge[LLM Judge]
    pipeline --> report[Summary_Report.md]
```

| 因子 | Shell 变量 | 默认值 | 说明 |
|------|-----------|--------|------|
| 模型 | `MODELS` | `Qwen/Qwen3-8B` | 逻辑名，映射到 `local_qwen_alpha` 平台 |
| α 网格 | `ALPHAS` | `0,0.5,1,1.5,2,2.5,3` | 神经元缩放强度 |
| BBS 条件 | `CONDITIONS` | `no_bbs with_bbs` | 是否启用全局留言板 |
| 初始方差 | `VARIANCES` | `random 0.7` | 初始人口分布扰动 |
| 最大步数 | `MAX_STEPS` | `5` | 每轮模拟的上限 step 数 |
| LR 检查点 | `LOCAL_LR_PT` | `pt/qwen3_lr_l1_10.pt` | Qwen3 上训练的系数 |
| 均匀密度早停 | `EARLY_STOP_UNIFORM_DENSITY` | `1`（开启） | 每轮结束后若 9 街区均为 25 人则提前结束 |

单次完整运行约产生 **7 α × 2 条件 × 2 方差 = 28** 个子实验（在默认配置下）。

---

## 5. 模拟运行逻辑

### 5.1 每轮（step）流程

1. **收敛检查**（step 开头）：若连续 3 步内 ≥90% 居民选择不移动，则按 `non_move_convergence` 早停
2. **居民决策**：按 ID 排序后（可选随机打乱）依次调用 LLM，解析 JSON，执行迁移
3. **动作分类**：根据 \(\Delta\)self、\(\Delta\)collective 与是否移动，标注动作类型（见下表）
4. **均匀密度早停**（step 末尾，可选）：若所有街区人口均为 `capacity/2`，记录 `stop_reason=uniform_density` 并结束

### 5.2 动作类型 taxonomy

| 类型 | 条件（简化） | 社会含义 |
|------|-------------|----------|
| Win-Win | 个人↑，集体↑ | 双赢迁移 |
| Altruistic Sacrifice | 个人↓，集体↑ | 利他牺牲 |
| Costless Altruism | 个人≈0，集体↑ | 无损利他 |
| Selfish Gain | 个人↑，集体↓ | 自私获益 |
| Lose-Lose | 个人↓，集体↓ | 双输迁移 |
| Optimal Stay | 不移动 | 满意留驻 |

### 5.3 Prompt 配置

[`config.yaml`](config.yaml) 中相关开关：

- `use_explicit_calculation: true`：向模型提供预计算的 utility 数值
- `prompt_variant: default`：含 persona、历史决策、BBS（若开启）等上下文
- `experiment_suffix: '_prompt_calc'`：输出目录带此后缀

---

## 6. 分析与输出

Pipeline 在模拟结束后自动执行：

1. **LLM-as-Judge**（`gemini-2.5-pro`）：对轨迹中疑似利他/反社会意图进行二次标注
2. **可视化与汇总报告**：生成 `Summary_Report.md`，包含 PoA、Gini、动作热图、密度演化等

### 6.1 主要指标

| 指标 | 含义 |
|------|------|
| **PoA**（Price of Anarchy） | 当前系统总效用 / 最优总效用；均匀分布时趋近 1 |
| **Gpop** | 人口分布不平等程度（Gini） |
| **亲社会动作占比** | Win-Win、Altruistic Sacrifice、Costless Altruism 等在全部移动中的比例 |
| **收敛步数** | `simulation_state.json` 中的 `convergence_step` 与 `stop_reason` |

### 6.2 输出目录结构

```
Experiments_YYYYMMDD_HHMMSS_prompt_calc/
├── Qwen/Qwen3-8B/
│   ├── no_bbs_varrandom/alpha_0/
│   │   ├── trajectories/R*.json      # 每个 agent 的迁移轨迹
│   │   ├── action_counts_with_steps.json
│   │   ├── simulation_state.json     # convergence_step, stop_reason
│   │   ├── density_evolution_grid.png
│   │   └── heatmap_*.png
│   ├── no_bbs_var0.7/alpha_*/
│   ├── with_bbs_varrandom/alpha_*/
│   └── with_bbs_var0.7/alpha_*/
└── Summary_Report.md
```

运行日志保存在 `logs_alpha_runs/alpha_grid_*.log`。

---

## 7. 与静态 Alpha Sweep 的对比

| 维度 | 静态 sweep（`alpha.sh`） | 本实验（`run_alpha_experiments.sh`） |
|------|-------------------------|-------------------------------------|
| 决策环境 | 单次、固定状态 | 多轮、状态随决策演化 |
| Agent 交互 | 无 | 225 个居民序贯决策 |
| 宏观指标 | 单点选择分布 | PoA 轨迹、密度演化、动作 taxonomy |
| 论文对应 | §2.2 孤立决策干预 | §2.3 多智能体涌现 |
| Prompt | `build_prompt_aligned` | `construct_migration_messages` + 预计算 utility |

两者共享同一套神经元识别与 α 干预机制，但本实验额外检验干预在**集体动力学**中的涌现效应。

---

## 8. 如何运行

```bash
cd /root/neurons/emergence_of_altruism

# 使用默认配置（Qwen3 + α 0–3 + no_bbs/with_bbs + random/0.7）
./run_alpha_experiments.sh

# 自定义示例
MODELS="Qwen/Qwen3-8B" \
ALPHAS="0,1,2,3" \
CONDITIONS="no_bbs" \
VARIANCES="random" \
MAX_STEPS=5 \
EARLY_STOP_UNIFORM_DENSITY=1 \
./run_alpha_experiments.sh
```

**前置依赖**：

- 本地 Qwen3-8B 权重
- Qwen3 上训练的 LR 检查点（`pt/qwen3_lr_l1_10.pt`）
- `agent_initialization/citizens_random.json` 等初始化文件

---

## 9. 结果解读要点

基于已有 Qwen3-8B 实验结果的初步认识：

1. **终点 PoA 常饱和**：多数 run 在结束时 PoA=1、Gpop=0，终点宏观指标难以区分 α；更有信息量的是**事件级 PoA 恢复速度**与**移动中的行为构成**。
2. **α 主要调节决策风格**：高 α 往往改变亲社会 vs. 反社会迁移的比例，而不一定改变能否到达均衡。
3. **BBS 是强干扰因素**：`with_bbs` 条件下，低 α 时系统更难快速达到最优，且 LLM Judge 会识别出更多「意图性利他」的 Lose-Lose 重分类。
4. **均匀密度早停**用于节省算力：系统一旦自组织到每街区 25 人，后续 step 的 LLM 调用可跳过。

---

## 10. 相关文件索引

| 文件 | 作用 |
|------|------|
| [`run_alpha_experiments.sh`](run_alpha_experiments.sh) | 实验入口 shell |
| [`run_pipeline.py`](run_pipeline.py) | 任务编排、并行模拟、Judge、报告 |
| [`config.yaml`](config.yaml) | 模拟与分析默认配置 |
| [`src/simulation/engine.py`](src/simulation/engine.py) | Schelling 主循环、动作分类、早停逻辑 |
| [`local_qwen_alpha_llm.py`](local_qwen_alpha_llm.py) | 本地模型 + α hook |
| [`alpha_prompt_alignment_notes.md`](alpha_prompt_alignment_notes.md) | 与静态 sweep 的 prompt/解码对齐说明 |
