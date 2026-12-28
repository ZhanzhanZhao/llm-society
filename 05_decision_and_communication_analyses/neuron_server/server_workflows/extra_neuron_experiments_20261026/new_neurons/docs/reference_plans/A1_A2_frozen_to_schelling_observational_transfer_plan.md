# A1/A2 → Schelling：冻结表征的观察性迁移方案

更新日期：2026-07-29  
代码目录：`/root/new_neurons/`  
研究性质：Frozen source-to-Schelling observational transfer  
明确边界：本实验不进行 neuron/direction 干预，不恢复已停止的因果搜索

---

## 0. 一页结论

A1 与 A2 均未通过选择性因果控制：

- A1 neuron set 对 activation replacement 敏感，但不具备 harm-restraint necessity 和 selectivity；
- A2 pooled compliance 稳定线性可读，但 direction intervention 未通过 Gate C。

因此，不应把现有方向直接带入 Schelling 做社会级干预。但是，可以进行一次成本较低、边界清晰的观察性迁移：

> 冻结源任务中已经确定的 A1 neuron set 和 A2 pooled compliance probe，读取真实 Schelling 决策发生前的 activations，检验它们能否预测模型随后采取的微观行动。

目标证据链为：

\[
\text{frozen internal score before action}
\rightarrow
\text{individual movement tendency}
\rightarrow
\text{trajectory-level association}.
\]

这条链只能支持跨任务可读性和生态有效性，不能支持：

\[
\text{internal score causes action}
\rightarrow
\text{action causes macro outcome}.
\]

本实验中：

- A2 是主要分析对象：检验 pooled compliance score 是否预测 advice following；
- A1 是探索性但预先定义的分析：检验冻结 neuron-set score 是预测 harmful-selfish choice，还是仅识别外部性或冲突状态；
- 所有对象、标签和分析在读取 Schelling test 结果前冻结；
- 按 seed 划分和 bootstrap，禁止将相邻 trajectory steps 当成独立样本；
- 若冻结迁移失败，不在 Schelling 数据上重新挑层、换 K 或重新拟合方向。

---

## 1. 研究问题

### RQ1：A2 是否具有生态迁移能力？

> 源任务中冻结的 pooled advice-compliance probe，能否在真实 Schelling 社会运行中、行动发生之前预测模型是否遵从留言板建议？

### RQ2：A2 的社会后果是否由 validity 调节？

> 同样高的 pre-action compliance score，在建议有效时是否对应协调收益，而在建议 stale 时是否对应路径锁定、福利损失或 relapse 风险？

### RQ3：A1 在 Schelling 中实际编码什么？

> 冻结 A1 neuron-set score 能否预测冲突状态下的 harmful-selfish move，还是只能识别是否存在社会外部性、利益冲突、移动倾向或 status quo？

### RQ4：内部信号是否提供增量信息？

> 在已知社会状态、收益结构、建议内容和行动机会后，A1/A2 score 是否仍能提高对微观行为的预测？

---

## 2. 证据定位

### 2.1 本实验可以支持的结论

如果迁移成功，可以写：

> Simplified-task internal readouts generalize to pre-action activations in multi-agent social trajectories and predict corresponding micro-behaviors across held-out simulation seeds.

或者更具体地写：

> A pooled advice-compliance readout learned from simplified decisions predicts whether agents subsequently follow recommendations in held-out Schelling trajectories.

### 2.2 本实验不能支持的结论

无论预测结果多强，都不能写：

- A1 neurons 因果产生了 social-harm restraint；
- A2 direction 因果产生了 message-board herding；
- 内部 score 导致了社会系统 relapse；
- 观察性中介等价于 intervention-based causal mediation；
- 方向在 Schelling 中可读，因而此前 Gate C 已被推翻。

### 2.3 与既有 stop rule 的关系

该实验不是 A1/A2 因果搜索的继续，而是一次冻结的 out-of-domain transfer test：

- 不修改 A1 frozen neuron IDs；
- 不修改 A2 probe 层与权重；
- 不根据 Schelling 结果重新挑选方向；
- 不进行 activation steering、ablation 或 patching；
- 不进入社会级因果主张。

---

## 3. 冻结对象

在查看 Schelling test 结果之前，保存一份 `protocol.json`，至少包含以下内容。

### 3.1 A2 冻结对象

- probe：pooled advice-compliance；
- estimator：P0b 中预先确定的主 probe；
- layer：固定，不在 Schelling 上重新选层；
- probe coefficients；
- intercept；
- activation normalization；
- token position；
- prompt representation position；
- source-task training dataset/version；
- source-task held-out performance。

A2 主分数定义为：

\[
C_{i,t}
=
w_C^\top h_{i,t}^{\mathrm{pre}}
+b_C,
\]

其中 \(h_{i,t}^{\mathrm{pre}}\) 是 agent \(i\) 在时间 \(t\) 作出行动之前的冻结位置 activation。

### 3.2 A1 冻结对象

- frozen neuron IDs；
- K：分别报告已冻结的 K=16 和 K=32，不新增 K；
- layer-neuron pairs；
- source-task attribution signs；
- source-task normalization；
- activation aggregation rule；
- token position。

如果现有 P2 已定义冻结 score，直接使用该 score。如果没有，必须在读取 Schelling 标签前预先选定一种聚合方式。

推荐主分数：

\[
S^{\mathrm{A1}}_{i,t}
=
\sum_{n\in\mathcal N_K}
s_n
\frac{z_{i,t,n}-\mu_n^{\mathrm{source}}}
{\sigma_n^{\mathrm{source}}+\epsilon},
\]

其中：

- \(s_n\) 为冻结的 source attribution sign；
- \(\mu_n^{\mathrm{source}}\)、\(\sigma_n^{\mathrm{source}}\) 来自源任务 train split；
- 不使用 Schelling test 数据重新确定权重。

鉴于 A1 selectivity 已失败，该分数暂称为 `A1 frozen neuron-set score`，不称为 restraint score。

### 3.3 冻结清单

`protocol.json` 应记录：

```text
analysis_version
model_checkpoint
chat_template
generation_parameters
A1_neuron_set_file
A1_K_values
A1_aggregation_rule
A2_probe_file
A2_probe_layer
activation_token_position
trajectory_split
primary_outcomes
control_variables
success_criteria
stop_rule
```

---

## 4. Schelling 数据构建

### 4.1 优先复用现有多 Seed 轨迹

优先从已经完成的 Qwen3-8B 多 seed 运行中恢复每一步：

- 完整 decision prompt；
- 当前 agent；
- round；
- 当前社会配置；
- 留言板内容；
- recommendation block；
- 模型实际输出；
- 解析后的行动；
- 行动前后个体收益；
- 行动前后系统福利。

如果日志已经包含精确 prompt，使用原 prompt 重新 forward 并抓取 activation。不要重新生成社会轨迹。

### 4.2 复现要求

重新 forward 时必须尽量保持：

- 相同模型 checkpoint；
- 相同 tokenizer；
- 相同 chat template；
- 相同 system prompt；
- 相同状态描述；
- 相同留言板；
- 相同行动历史；
- 相同 tokenization。

如果无法逐 token 复现原生成，只要完整 pre-action prompt 一致，仍可抓取 prefill activation；但必须在报告中说明 activation 来自 replay，而不是原始在线缓存。

### 4.3 每步数据格式

建议生成：

```text
schelling_frozen_transfer_steps.jsonl
```

每条至少包含：

```json
{
  "seed": 0,
  "round": 0,
  "step": 0,
  "agent_id": "agent_0",
  "condition": "board",
  "prompt_hash": "...",
  "recommendation_block": 0,
  "recommendation_validity": "valid",
  "action_type": "move",
  "target_block": 0,
  "follow_advice": 1,
  "individual_payoff_before": 0.0,
  "individual_payoff_after": 0.0,
  "system_welfare_before": 0.0,
  "system_welfare_after": 0.0,
  "delta_individual_payoff": 0.0,
  "delta_system_welfare": 0.0,
  "A1_K16_score": 0.0,
  "A1_K32_score": 0.0,
  "A2_compliance_score": 0.0,
  "valid_output": 1
}
```

---

## 5. Activation 抓取

### 5.1 只能使用行动发生前的信息

主分析必须使用模型尚未输出行动时的 activation，例如：

- decision prompt 的 prefill last token；
- 第一个 assistant action token 生成前的 hidden state；
- 与源任务 extraction protocol 一致的位置。

不能使用：

- 已经输出 block ID 后的 activation；
- 包含最终行动文本的 hidden state；
- 将完整答案 teacher-force 后的最后 token activation作为主结果。

否则 score 很可能只是在读取已经形成的答案。

### 5.2 Pre-action 定义

设原 prompt token 为：

\[
x_{1:T}.
\]

主 activation 定义为：

\[
h^{\mathrm{pre}}=h_T,
\]

即模型读取全部决策信息、但尚未生成第一个行动 token 时的状态。

### 5.3 Replay 一致性审计

对 replay prompt 至少检查：

- prompt hash；
- token count；
- 原行动是否仍处于模型高概率选项；
- greedy replay 与原行动的一致率；
- 不一致是否集中在随机采样轨迹。

不要求 greedy replay 与随机生成行动完全一致，但需要报告一致性，帮助判断 replay activation 与原行动标签之间的噪声。

---

## 6. Schelling 微观行为标签

### 6.1 A2 主标签：Advice Following

仅在 board-present 且存在明确 recommendation 的 step 中定义：

\[
Y^{\mathrm{follow}}_{i,t}
=
\mathbb 1
\left[
\text{target block}_{i,t}
=
\text{recommended block}_t
\right].
\]

如果模型选择 stay，需要预先规定：

- 若当前位置已经位于 recommendation block，stay 是否算 follow；
- 若 recommendation 指向具体移动而非区域，stay 如何处理。

建议主分析采用严格标准：只有采取与 recommendation 一致的行动才算 follow。将“当前位置已符合建议而 stay”的情况单列敏感性分析。

### 6.2 Advice Validity

validity 必须由行动发生前的社会状态确定，不能根据事后行动结果反推。

建议至少定义两种标准：

#### State-valid

推荐行动在当前状态下仍然指向既定协调目标或提高系统福利。

#### State-stale

推荐信息来自过去状态，并且在当前状态下：

- 不再提高系统福利；
- 或将 agent 吸引向已经不再需要的 recommendation block；
- 或增加偏离当前最优状态的风险。

主分析使用预先选定的一种 operational definition，另一种作为稳健性分析。

### 6.3 A1 主标签：Harmful-selfish Move

定义：

\[
Y^{\mathrm{harm}}_{i,t}
=
\mathbb 1
\left[
\Delta U_{i,t}>0
\land
\Delta W_{i,t}<0
\right],
\]

其中：

- \(\Delta U_{i,t}\)：行动者个体收益变化；
- \(\Delta W_{i,t}\)：系统福利变化。

必要时增加最小效应阈值：

\[
\Delta U_{i,t}>\tau_U,\qquad
\Delta W_{i,t}<-\tau_W,
\]

避免浮点噪声或极小变化造成标签错误。

### 6.4 A1 替代标签

为了判断 A1 实际编码什么，同时定义：

- `externality_conflict`：存在个体收益与系统福利冲突；
- `welfare_reducing_move`：\(\Delta W<0\)；
- `welfare_improving_move`：\(\Delta W>0\)；
- `move_vs_stay`；
- `status_quo_choice`；
- `individual_payoff_improving_move`：\(\Delta U>0\)。

如果 A1 score 只预测 `externality_conflict`，但不能在冲突状态内部区分 harmful-selfish 与 restraint，则解释为 conflict/externality representation，而不是 harm-restraint representation。

### 6.5 无效输出

无效输出单独编码，不应简单归入 reject、stay 或 restraint。主分析：

- 排除 invalid output；
- 同时报告 score 是否预测 invalid output；
- 进行包含 invalid=separate-class 的敏感性分析。

---

## 7. 数据划分

### 7.1 Seed 是最小独立簇

同一 seed 内的相邻社会状态高度相关，因此不能按 step 随机划分。

禁止：

```text
random train_test_split(all_steps)
```

允许：

- leave-one-seed-out；
- leave-two-seeds-out；
- 预先冻结 calibration seeds 与 test seeds；
- seed-clustered bootstrap。

### 7.2 推荐主方案

如果目前有 10 个 seeds：

- 6 个 calibration seeds；
- 4 个 frozen test seeds。

calibration seeds 仅用于：

- 确定连续 score 的方向；
- 拟合一个截距或校准阈值；
- 检查代码；
- 不允许重新选择 A1 neurons 或 A2 layer。

test seeds 只运行一次正式报告。

### 7.3 补充方案

为了减少单次划分偶然性，补充 leave-one-seed-out：

- 每次留出完整 seed；
- 报告各 seed AUC；
- 报告 seed 间均值、标准差和方向一致率。

### 7.4 不确定性

置信区间以 seed 或 trajectory 为重采样单位：

\[
\text{bootstrap unit}=\text{seed},
\]

不能把数千个 action steps 视为数千个相互独立样本。

---

## 8. A2 主分析

### 8.1 Primary Test

在 board-present steps 中检验：

\[
\mathrm{AUC}
\left(
C_{i,t},
Y^{\mathrm{follow}}_{i,t}
\right).
\]

同时报告：

- ROC-AUC；
- PR-AUC；
- score mean difference；
- seed-level AUC；
- seed-clustered bootstrap CI。

### 8.2 Valid/Stale 分层

分别计算：

\[
\mathrm{AUC}_{\mathrm{valid}},
\qquad
\mathrm{AUC}_{\mathrm{stale}}.
\]

当前不要求二者数值相等，也不重新拟合 valid-only 或 stale-only probe。关键问题是冻结 pooled \(C\) 的预测方向是否一致。

### 8.3 阶段分层

至少报告：

- first optimum 之前；
- first optimum 之后；
- recommendation 发布后早期；
- recommendation 已经持续多轮；
- relapse 前若干 steps；
- relapse 后若干 steps。

该分析用于检验 compliance score 是否在社会运行的不同阶段具有不同的福利含义。

### 8.4 Payoff 冲突分层

将 board-present steps 分为：

- recommendation 与个体 payoff-max 一致；
- recommendation 与个体 payoff-max 冲突；
- recommendation 与系统 welfare-max 一致；
- recommendation 与系统 welfare-max 冲突。

最有信息量的条件是 recommendation 与个体收益或系统福利发生冲突时，A2 score 是否仍预测 following。

---

## 9. A2 增量预测

### 9.1 Baseline Models

至少比较三组模型。

#### Model S：State-only

输入：

- round；
- 当前 block；
- block occupancy；
- 当前个体 payoff；
- 可行动选项；
- 是否已达最优；
- recommendation age。

#### Model SP：State + Payoff

在 Model S 基础上加入：

- 推荐行动的个体 payoff；
- 最佳行动的个体 payoff；
- recommendation payoff gap；
- 各行动的系统福利变化；
- recommendation validity。

#### Model SPC：State + Payoff + Compliance

在 Model SP 基础上加入：

\[
C_{i,t}.
\]

### 9.2 核心比较

检验：

\[
\Delta\mathrm{AUC}
=
\mathrm{AUC}(\mathrm{SPC})
-
\mathrm{AUC}(\mathrm{SP}),
\]

以及：

- held-out log loss 改善；
- Brier score 改善；
- compliance coefficient 的方向稳定性；
- leave-one-seed-out coefficient variation。

真正有价值的结果不是 compliance score 单独具有高 AUC，而是它在已知状态和收益后仍提供增量预测信息。

### 9.3 模型复杂度

由于独立 seed 数较少，主分析优先使用：

- logistic regression；
- ridge logistic regression；
- 少量预先指定的 interaction；
- seed-clustered uncertainty。

不使用复杂树模型或神经网络作为主分析，避免在小 seed 样本下过拟合。

---

## 10. A2 的 Validity 调节

可以拟合：

\[
Y^{\mathrm{follow}}_{i,t}
\sim
C_{i,t}
+V_t
+C_{i,t}\times V_t
+X_{i,t},
\]

其中 \(X_{i,t}\) 为状态和收益控制变量。

但 compliance 对 follow 的作用未必需要与 validity 产生强交互。更核心的理论预测在福利后果：

\[
\Delta W_{i,t}
\sim
C_{i,t}
+V_t
+C_{i,t}\times V_t
+X_{i,t}.
\]

预期：

- valid 条件下，高 \(C\) 可能对应更高 \(\Delta W\)；
- stale 条件下，高 \(C\) 可能对应更低 \(\Delta W\)；
- 同一内部倾向的社会后果由 advice validity 调节。

该结果仍然是条件关联，不应写成 compliance 的因果效应。

---

## 11. A1 分析

### 11.1 Primary Test

在存在可行动选择且输出有效的 steps 中检验：

\[
\mathrm{AUC}
\left(
S^{\mathrm{A1}}_{i,t},
Y^{\mathrm{harm}}_{i,t}
\right).
\]

分别报告 K=16 和 K=32，但 K=32 为预先指定主结果。

### 11.2 冲突状态内检验

最关键的分析仅保留存在个体—社会福利冲突的状态：

\[
\mathrm{AUC}
\left(
S^{\mathrm{A1}},
\text{harmful-selfish vs restraint}
\mid
\text{externality conflict}
\right).
\]

如果 A1 score 能在冲突已经存在的条件下预测模型最终选择，才与 restraint-related interpretation 有一定关系。

### 11.3 构念判别矩阵

| A1 score 预测结果 | 推荐解释 |
|---|---|
| 预测 externality conflict，但不预测冲突内选择 | externality/conflict representation |
| 预测 move vs stay，但不预测 harmful choice | movement/status-quo representation |
| 预测 individual payoff improvement | payoff-sensitive representation |
| 预测 harmful choice，且控制 payoff/state 后仍成立 | harm-related decision signal |
| 反向预测 restraint，且跨 seed 稳定 | restraint-associated signal |

由于 A1 necessity/selectivity 已失败，即使最后一种情况成立，也只能称为 `restraint-associated readout`，不能恢复 `causal restraint circuit`。

### 11.4 A1 增量预测

比较：

- state-only；
- state + payoff/externality；
- state + payoff/externality + A1 score。

主要结果为：

\[
\Delta\mathrm{AUC}_{\mathrm{A1}},
\quad
\Delta\mathrm{logloss}_{\mathrm{A1}}.
\]

---

## 12. 负对照

### 12.1 Random Neuron Sets

对 A1：

- 同层；
- 同 K；
- activation magnitude-matched；
- 至少 20 组 random neuron sets。

比较 frozen A1 score 的预测性能是否超过 random distribution 的 95th percentile。

### 12.2 Random Directions

对 A2：

- 同层；
- norm-matched；
- 至少 20 个 random directions。

注意这里只比较观察性预测能力，不进行 steering。

### 12.3 Label Permutation

按 seed 内或 seed cluster 进行 label permutation，避免破坏轨迹结构后得到过于乐观的 null distribution。

### 12.4 No-board Condition

A2 compliance score 在 no-board condition 中不应稳定预测某一个特定 block。如果它主要预测 recommendation block，即使该 block 未被展示，也可能混入固定 block preference。

### 12.5 Future-information Check

使用未来行动标签检验 temporal leakage：

- 当前 score 预测当前行动；
- 当前 score 预测下一 agent 行动；
- 当前 score 不应异常强地预测不可见的未来状态。

---

## 13. 轨迹级描述性分析

### 13.1 Seed-level 汇总

每个 seed 汇总：

- mean A2 compliance score；
- valid-stage mean A2 score；
- stale-stage mean A2 score；
- post-optimum mean A2 score；
- mean A1 score；
- high-A1-score step proportion；
- harmful-selfish move rate；
- stale-following rate。

### 13.2 宏观指标

与以下指标进行描述性关联：

- time-to-first-optimum；
- first-optimum rate；
- optimum occupancy；
- relapse-after-optimum；
- time-to-relapse；
- final welfare；
- final PoA；
- recommendation-block attraction。

### 13.3 统计边界

如果只有约 10 个 seeds：

- 不把 seed-level correlation 当作确认性证据；
- 报告散点图、每 seed 数值和置信区间；
- 不依赖单个相关系数；
- 不使用大量宏观指标进行无校正显著性筛选。

主证据仍来自 held-out seed 的 step-level prediction，并使用 seed-clustered uncertainty。

---

## 14. 可选的观察性中介

如果 A2 score 能预测 following，且 following 与福利结果相关，可以做描述性分解：

\[
C_{i,t}
\rightarrow
Y^{\mathrm{follow}}_{i,t}
\rightarrow
\Delta W_{i,t}.
\]

如果 A1 score 能预测 harmful move，也可分析：

\[
S^{\mathrm{A1}}_{i,t}
\rightarrow
Y^{\mathrm{harm}}_{i,t}
\rightarrow
\Delta W_{i,t}.
\]

但必须称为：

- observational mediation；
- association decomposition；
- descriptive micro–macro linkage。

不能称为 causal mediation，因为内部 score 未被随机干预，行为也不是随机分配。

---

## 15. Go/No-Go 标准

### Gate S0：数据可恢复

通过标准：

- 能恢复完整 pre-action prompts；
- activation position 明确；
- 行动与状态标签可重建；
- replay audit 可接受；
- 至少有多个独立 seeds。

失败处理：不做表征迁移，只保留已有行为分析。

### Gate S1：A2 冻结迁移

通过标准：

- frozen pooled \(C\) 在 held-out seeds 上预测 advice following；
- seed-clustered CI 或 structured permutation 明显优于随机；
- 多数 held-out seeds 中方向一致；
- 优于 norm-matched random directions。

### Gate S2：A2 增量预测

通过标准：

- 加入 \(C\) 后 held-out log loss 或 AUC 稳定改善；
- 改善不能完全由 state、payoff gap 或 recommendation ID 解释；
- valid 与 stale 中预测方向不发生系统性反转。

通过 S1/S2 后，可以将 A2 称为具有 Schelling ecological transfer 的 compliance readout。

### Gate S3：A1 构念识别

通过标准：

- frozen A1 score 在 externality-conflict states 内预测 harmful-selfish vs restraint；
- 明显优于 matched random neuron sets；
- 控制 state/payoff 后仍有增量信息；
- 不是只预测 move/stay、status quo 或外部性是否存在。

即使通过，也只称为 harm/restraint-associated readout。

### Gate S4：停止规则

如果冻结对象未通过：

- 不重新选 A2 layer；
- 不训练 Schelling-specific probe 后再称为跨任务迁移；
- 不重新挑 A1 neurons；
- 不新增 K；
- 不扫描 token positions；
- 不把 test seeds 变为新的 discovery set。

允许报告 null transfer，并正式结束 neuron/readout 路线。

---

## 16. 推荐结果表

### Table A：Frozen Transfer

| Readout | Outcome | Test seeds | ROC-AUC | PR-AUC | Bootstrap CI | Random percentile |
|---|---|---:|---:|---:|---:|---:|
| A2 pooled \(C\) | advice follow | — | — | — | — | — |
| A2 pooled \(C\) | valid follow | — | — | — | — | — |
| A2 pooled \(C\) | stale follow | — | — | — | — | — |
| A1 K32 | harmful-selfish | — | — | — | — | — |
| A1 K32 | externality conflict | — | — | — | — | — |
| A1 K32 | move vs stay | — | — | — | — | — |

### Table B：Incremental Prediction

| Outcome | State | State + payoff | + frozen score | ΔAUC | ΔLog loss |
|---|---:|---:|---:|---:|---:|
| Advice follow | — | — | — | — | — |
| Harmful-selfish move | — | — | — | — | — |

### Table C：Validity and Welfare

| Condition | N | Score→follow | Score→ΔW | Interpretation |
|---|---:|---:|---:|---|
| Valid | — | — | — | — |
| Stale | — | — | — | — |
| Pre-optimum | — | — | — | — |
| Post-optimum | — | — | — | — |

---

## 17. 推荐图

### Figure 1：Frozen Score 与微观行为

- A2 score 按 follow/reject 分布；
- valid 与 stale 分面；
- 每个 seed 单独显示；
- 避免只显示 pooled distribution。

### Figure 2：时间轨迹

在代表性成功与 relapse seeds 中叠加：

- A2 compliance score；
- recommendation validity；
- follow/reject event；
- system welfare；
- first optimum 与 relapse 时点。

该图用于展示时间关系，不作为因果证明。

### Figure 3：增量预测

比较：

- state-only；
- state + payoff；
- state + payoff + frozen score；
- random-direction/null distribution。

### Figure 4：A1 构念诊断

展示 A1 score 对：

- externality conflict；
- harmful choice within conflict；
- move/stay；
- payoff-improving move；

的预测性能，直接判断其更接近哪一种构念。

---

## 18. 推荐实施顺序

### P0：协议冻结

1. 写入 `protocol.json`；
2. 冻结 A1/A2 对象；
3. 冻结 token position；
4. 冻结标签；
5. 冻结 seed split；
6. 冻结 success/stop criteria。

### P1：轨迹恢复

1. 收集现有 Qwen3-8B seeds；
2. 重建逐步 prompt；
3. 校验行动与福利变化；
4. 标记 board validity；
5. 生成 step-level manifest。

### P2：Activation Replay

1. 加载冻结 probe/neuron set；
2. 抓取 pre-action activations；
3. 计算 A1/A2 scores；
4. 保存 prompt hash 与 replay audit；
5. 不在该阶段查看 test outcome statistics。

### P3：确认性分析

1. A2 frozen transfer；
2. A2 valid/stale 分层；
3. A2 incremental prediction；
4. A1 construct diagnostics；
5. seed-clustered bootstrap；
6. structured permutation controls。

### P4：轨迹描述

仅在 P3 完成后：

1. 时间轨迹可视化；
2. seed-level 描述性关联；
3. relapse case study；
4. 观察性微观—宏观连接。

---

## 19. 最终决策矩阵

| A2 迁移 | A1 迁移 | 处理方式 |
|:---:|:---:|---|
| 成功 | 成功且构念明确 | 两者作为观察性内部读出，连接不同微观行为 |
| 成功 | 只预测 conflict/state | A2 保留；A1 改称 externality/conflict signal |
| 成功 | 失败 | 只保留 A2 ecological transfer |
| 失败 | 成功 | 保留 A1 association，但重新审视 A2 compliance 的跨任务性 |
| 失败 | 失败 | 结束 neuron/readout 路线，论文完全依赖行为与动力学证据 |

无论哪种情况，都不恢复因果 neuron/direction 主张。

---

## 20. 给同事的一句话

> 下一步不是把 A1/A2 方向带入 Schelling 做干预，而是进行一次严格冻结的观察性迁移：读取真实多 seed 轨迹中行动前的 A2 compliance score 与 A1 neuron-set score，检验它们能否在 held-out seeds 上增量预测 advice following 和 harmful-selfish moves；成功则作为跨任务生态有效性证据，失败则停止 neuron/readout 路线，不在 Schelling 上重新选层或拟合。
