# A1/A2 → Schelling：冻结观察性迁移试点（给同事）

更新日期：2026-07-31  
代码：`/root/new_neurons/emergence_of_altruism/`（独立拷贝，不改原 `neurons/`）  
协议：`docs/schelling_frozen_observational_transfer_plan.md`  
本步分析：`docs/schelling_pilot_42_44_analysis.md`  
数值产物：`/workspace/data/new_neurons/schelling_frozen_transfer/pilot_42_44/`

---

## 0. 一页结论

在 A1/A2 **因果路线已停止** 的前提下，我们做了一次边界清晰的试点：

> 不干预、不重选层/神经元；在真实 Schelling 多 agent 轨迹中，于**行动前**读取冻结的 A2 pooled compliance 分数与 A1 neuron-set 分数，检验它们能否预测随后的微观行为。

### 试点设置

| 项 | 设定 |
|---|---|
| 模型 | Qwen3-8B |
| 条件 | `with_bbs`，variance `0.7` |
| Alpha | **1**（无 neuron scaling；非干预） |
| Seeds | **42, 43, 44**（独立仿真 run） |
| 样本量 | **3150** 条 pre-action readout |
| 抓取位置 | decision prompt 末 token（生成前 prefill） |

### 核心结果

| 检查 | 结果 |
|---|---|
| 技术通路（在线抓 A1/A2） | **成功** |
| A2 → advice following（跨 seed） | **不稳定** |
| 试点 Gate S1 读数 | **FAIL_unstable_across_seeds** |
| A1 → harmful-selfish | **不支持**（事件极稀；更像 move/payoff 信号） |

**seed-wise A2 AUC（strict follow）：**

| Seed | Follow 率 | AUC |
|---:|---:|---:|
| 42 | 10.7% | 0.59 |
| 43 | 20.8% | 0.52 |
| 44 | 21.9% | **0.75** |
| pooled | 18.3% | 0.52 |

Leave-one-seed-out：方向不一致，mean AUC ≈ **0.44**。

### 给项目的直接含义

1. **方法可用**：冻结 readout 可以嵌进 Schelling 在线仿真，不必先做完整 offline replay。
2. **证据不够**：单个 seed（尤其 44）上的中等 AUC **不能**外推为跨任务 ecological transfer。
3. **与既有 stop rule 一致**：本结果**不**推翻 A2 Gate C，也**不**恢复 A1 因果 neuron 主张。
4. **决策分叉**（见 §6）：扩独立 seed 再验，或对冻结 9-run 做 replay，或按 Gate S4 结束 neuron/readout 路线。

---

## 1. 为什么做这一步（定位）

此前：

- **A2**：pooled \(C\) 源任务可读（Gate A），但交叉迁移不对称（Gate B），干预未过 Gate C → 降为 probe-level。
- **A1**：attribution 有条件通过，但 necessity/selectivity 失败 → 不进入社会级因果。

协议明确下一步不是干预，而是：

\[
\text{frozen score before action}
\rightarrow
\text{micro-behavior}
\quad\text{（held-out seeds）}
\]

只支持**跨任务可读性 / 生态关联**，不支持因果中介或社会级操控。

---

## 2. 我们实际做了什么

### 2.1 工程

- 将 `emergence_of_altruism` 拷贝到 `new_neurons/`，保证修改独立。
- 在 `LocalQwenAlphaLLM.generate` 中于生成前做一次 prefill，计算：
  - **A2**：L28 residual · 冻结 pooled \(C\) 方向；
  - **A1**：冻结 K16/K32 MLP neuron-set 的 signed sum（源任务 μ/σ 尚未接入）。
- 分数写入 `frozen_readouts.jsonl` 与逐步 trajectory JSON。

### 2.2 标签（分析阶段硬化）

- **推荐 block**：留言板按 likes 取顶帖；优先解析 `stay/move/offers + Block ID`。
- **主标签 follow**：`to_block == recommended_block`（strict）。
- 敏感性：已在推荐处 stay；以及 `[LIKE_POST N]` 对齐（结论与 strict 同向）。

### 2.3 统计边界

- 独立单位 = **仿真 seed**，不是 step。
- 主表为 **seed-wise AUC**；pooled 仅作描述。
- 不做层重选、不重拟合 probe、不做干预。

---

## 3. 主要结果

### 3.1 A2：能否预测 advice following？

- seed 44：AUC ≈ 0.75，follow 与 reject 均分有可见分离。
- seed 42：AUC ≈ 0.59，弱。
- seed 43：AUC ≈ 0.52，近随机。
- **pooled AUC ≈ 0.52**，会被“好 seed”误导；正式叙述必须以 seed 为簇。

LOSO 仅允许校准分数方向（不重拟合权重）时，三折方向不一致，mean AUC 降到约 0.44——说明**不是**稳定的跨 seed 信号。

### 3.2 A1：编码的是什么？

| 构念候选 | Base rate | AUC (K32) |
|---|---:|---:|
| harmful-selfish | 0.9% | ~0.55 |
| externality conflict | 2.6% | ~0.42 |
| move vs stay | 22.7% | ~0.60 |
| payoff-improving | 12.4% | ~0.64 |

harmful 事件太少，不能支撑 restraint 主张。相对更像 **movement / payoff-sensitive** 读出。冲突状态内 harm AUC≈0.66（n=83）仅为探索性线索。

### 3.3 行为背景差异（有助于理解 seed 异质）

- seed 42 很早收敛，大量 Optimal Stay，follow 率低（~11%）。
- seed 43/44 跑满 5 step，follow 率更高（~21%），且 Lose-Lose / Win-Win 更多。

异质性本身说明：把多个 seed 的 step 池在一起谈“准确率”不合适。

---

## 4. 可以写 / 不可以写

### 可以写

> 我们实现了冻结 A1/A2 readout 在 Schelling 多 agent 轨迹中的行动前在线读取；在 3 个独立 seed 上，A2 compliance 分数与 advice following 的关联**跨 seed 不稳定**（仅 1/3 seed 达到中等 AUC）。

或更保守：

> 在线监测通路已打通；当前样本量下尚不能确认源任务 compliance probe 具有稳定的 Schelling ecological transfer。

### 不可以写

- A2 方向已在 Schelling 中被验证为因果 compliance 轴；
- 本结果推翻或替代 Gate C；
- A1 neuron set 是 harm-restraint circuit；
- pooled AUC 或单一 seed_44 代表确认性迁移成功。

---

## 5. 与正式协议的关系（重要）

本步是 **方法试点 + 探索性 seed 扫描**，**不是**协议中冻结的 5+4 confirmatory split 的正式 Gate S1。

正式确认若继续，仍需满足：

- 预先冻结 seed 划分后再看结果；
- seed-clustered 不确定性；
- 不因本试点重选 A2 层或 A1 神经元。

---

## 6. 请同事对齐的决策选项

| 选项 | 含义 | 建议何时选 |
|---|---|---|
| **A. 扩独立 seed** | 再跑若干 `alpha=1, with_bbs` seed，先写入 protocol 再分析 | 认为异质性可能被 3 seed 放大，值得低成本再验 |
| **B. Offline replay 确认集** | 对已冻结的历史多 run 轨迹重建 prompt 并抓 activation | 希望严格对齐原 9-run 协议、避免新生成噪声 |
| **C. Gate S4 收口** | 结束 neuron/readout 路线；论文以行为与动力学为主，A1/A2 仅作源任务 probe 附录 | 认为跨 seed 不稳已足够信息，不想继续烧 GPU |

**我们倾向：** 若资源紧，优先 **C** 或小规模 **A（+4–6 seed）**；若要坚持协议原文的确认框架，再做 **B**。无论哪条，都**不**恢复因果干预搜索。

---

## 7. 一句话版（可直接转发）

> Schelling 冻结观察性迁移试点（seeds 42–44，alpha=1，在线抓 A1/A2）已完成：通路通，但 A2→follow 跨 seed 不稳定（AUC 0.52/0.59/0.75；LOSO≈0.44），A1 不像 harm-restraint；试点 Gate S1 失败。下一步需在「扩 seed / 正式 replay / 停止 readout 路线」中择一，且不重开因果搜索。

---

## 8. 附件路径

| 内容 | 路径 |
|---|---|
| 总方案 | `docs/schelling_frozen_observational_transfer_plan.md` |
| P0 冻结协议 | `/workspace/data/new_neurons/schelling_frozen_transfer/protocol.json` |
| 本步详细表 | `docs/schelling_pilot_42_44_analysis.md` |
| 机器可读报告 | `.../pilot_42_44/pilot_analysis_report.json` |
| 逐步标签数据 | `.../pilot_42_44/pilot_steps_labeled.jsonl` |
| 运行脚本 | `emergence_of_altruism/run_alpha_experiments.sh` |
| 分析脚本 | `scripts/analyze_schelling_pilot_42_44.py` |
