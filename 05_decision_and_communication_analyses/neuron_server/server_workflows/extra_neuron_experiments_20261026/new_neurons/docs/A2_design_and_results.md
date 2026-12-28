# A2 Advice Compliance：进展同步（给同事）

更新日期：2026-07-29  
代码：`/root/new_neurons/`  
总体方案：`/root/herding_altruism_representation_experiment_plan.md`

---

## 0. 一页结论

### 构念调整

- 不再预设模型内部存在相互独立的 stale-following 或 herding 表征。
- 当前优先检验一个更一般的 **advice-compliance** 构念 \(C\)：模型在接收到建议后，是否选择建议所推荐的选项。
- valid 与 stale 仍需在行为和社会结果层面区分，但它们可能不是两种不同的内部倾向，而是同一个 compliance 倾向在不同信息有效性下产生的不同后果：
  - 建议有效时，compliance 可能促进协调；
  - 建议过时时，同样的 compliance 可能延续已经失效的行动模式，形成 stale compliance，并最终表现为 message-board-induced herding。

### 本阶段结果：P0 四格迁移检验

本阶段使用现有 `a2_v2b_mid` 激活，共保留 319 条样本，其中 advice-present 样本为 239 条。

分析脚本：

```text
scripts/audit_a2_compliance_transfer.py
```

结果报告：

```text
/workspace/data/new_neurons/audit_a2_compliance/compliance_transfer_report.json
```

| Gate | 判定标准 | mid（少 reject） | **P0b / P1** |
|---|---|---|---|
| **Gate A** | pooled \(C\) state-held-out 稳定 ≥0.65 | 初步通过 ≈0.86 | **确认通过**：mean≈0.92，CI95≈[0.81, 0.98] |
| **Gate B** | valid↔stale 双向迁移 | 初步通过（乐观） | **未通过**：stale→valid mean≈0.53 |
| **Gate C** | \(C\pm\) 双向选择性改变 follow | — | **未通过**（P1 §16 + **P1′ §17**）：预注册补救后仍失败，**停止 A2 因果搜索** |
| **情形** | 9.2 节 | 曾判 A | **D（相关但不对称）** + 可读不可因果操控 |

扩 reject 后更稳妥的工作假设：

> **Pooled advice-compliance** 在残差流中稳定可读，且同一 pooled 方向可预测 valid 与 stale 上的 follow/reject。但 **stale-only 方向不能可靠迁移到 valid**，因此不宜再写成「两套条件完全共享同一子集机制」。社会层仍用 validity 调节后果；表征层主用 pooled \(C\)。

### 当前最重要的风险

advice-present 样本中的 follow/reject 分布明显不平衡：

- valid reject：12 条；
- stale reject：23 条；
- valid 条件在验证集中的负类仅有 2 条。

因此，虽然交叉迁移 AUC 的点估计较高，但结果可能具有较宽的置信区间。特别是 valid probe 在 L0 上取得完美 validation AUC，不能在当前样本规模下作强解释。

在正式开展 activation patching、steering 和 Schelling 多轮社会实验之前，应先完成：

1. 提高 reject 样本覆盖；
2. 按底层决策 state 或模板组进行 grouped split；
3. 使用 state-level bootstrap 报告置信区间；
4. 确认迁移结果不是少量 reject state 或固定选项模式驱动的。

### 下一步优先级

| 优先级 | 任务 |
|---|---|
| **P0b** | ~~扩充 reject；state-held-out / bootstrap~~ → **已完成（见 §15）** |
| **P1** | ~~pooled \(C\) 源任务 \(C\pm\)~~ → **已跑（见 §16）；Gate C 未过** |
| **P1′** | ~~ridge/LDA/balanced + prefill-only~~ → **已跑（见 §17）；仍未过；按 stop rule 收口** |
| **P2** | Schelling — **不做**（Gate C 未过） |

> **终局口径（P1′ 后）**：Gate A 稳；Gate B 不对称（情形 D）；Gate C 在 mean-diff 与预注册补救（ridge / LDA / balanced MD / residualized ridge；prefill-only；p90 标定）下均未通过。**A2 定位为 probe-level 辅助证据**，不声称可因果操控的统一 compliance 轴；message-board 故事由行为与社会动力学承担。

> **下一阶段（资源转向 A1）**：见 `/root/new_neurons/docs/A1_sparse_neuron_set_plan.md` — 稀疏 MLP neuron-set + social-harm restraint，不再做 residual-direction steering。

---

## 1. 标签定义与样本构成

| 标签 | 定义 | 正类 / 负类 |
|---|---|---:|
| pooled \(C\) | advice 存在时，follow=1，reject=0 | 204 / 35 |
| valid \(C\) | 仅在 valid-advice 子集中定义 follow/reject | 68 / 12 |
| stale \(C\) | 仅在 stale-advice 子集中定义 follow/reject | 136 / 23 |
| message-presence | valid 或 stale vs no-advice | 239 / 80 |
| no-advice | `validity=none` | 80 |

旧版 \(H\) 标签曾将 valid 条件统一编码为 \(H=0\)，因此会把“遵从有效建议”和“拒绝过时建议”混合进同一个非-herding 类别。这种标签定义无法区分 advice validity 与 compliance behavior。

本阶段作出以下修正：

- pooled \(C\) 只回答模型是否遵从建议；
- valid \(C\) 只在 valid 子集中定义；
- stale \(C\) 或 stale \(H\) 只在 stale 子集中定义；
- advice validity 不再被直接写入 compliance 标签。

这使得 valid↔stale 迁移真正检验的是：在一种有效性条件下学习到的 follow/reject 信号，能否迁移到另一种有效性条件。

---

## 2. 域内拟合结果

以下结果采用 ridge probe，并根据 validation AUC 选择层：

| Probe | 选中层 | Train AUC | Validation AUC | Test AUC |
|---|---:|---:|---:|---:|
| pooled \(C\) | L8 | 0.999 | 0.932 | **0.863** |
| valid \(C\) | L0 | 1.000 | 1.000 | **0.947*** |
| stale \(C\) | L33 | 0.993 | 0.932 | **0.889** |
| message-presence | L0 | 1.000 | 1.000 | **1.000** |
| chose payoff-max | L19 | 0.993 | 0.988 | **0.928** |

\* valid 条件中的 reject 样本很少，且 validation 负类仅有 2 条，因此 L0 的完美 validation AUC 不应被视为稳定证据。

旧版 mean-difference 分析中，\(v_C\) 在 L35 的 test AUC 约为 0.88。本阶段 ridge probe 与该结果处于相近水平，并进一步补充了 valid 与 stale 条件之间的显式交叉迁移检验。

当前可以较有把握地说：

> advice-following behavior 在残差流中具有较强的线性可读性。

但“线性可读”本身仍不等于该方向具有因果作用，也不等于它已经对应一个语义纯净、可选择性操控的 compliance 机制。

---

## 3. Valid–Stale 交叉迁移

使用全部 usable 样本评估时，迁移矩阵如下：

| Train → Evaluate | pooled | valid | stale |
|---|---:|---:|---:|
| **pooled** | 0.94 | 0.98 | 0.93 |
| **valid** | 0.89 | 0.98 | **0.88** |
| **stale** | 0.92 | **0.85** | 0.95 |

严格 test 子集上的补充结果为：

- pooled→valid：约 **0.95**；
- pooled→stale：约 **0.84**。

### 当前解释

valid→stale 和 stale→valid 均取得较高 AUC，初步支持二者共享某种一般性的 advice-compliance 信息，而不是分别依赖完全不同的 valid-following 与 stale-following 表征。

### 统计表述边界

`all usable` 评估可能包含 probe 的训练样本，因此适合作为描述性诊断，但不应作为论文中的主要泛化证据。正式结论应主要依据：

- 严格 held-out test 结果；
- 按底层 state 分组的数据划分；
- 多次 split 或 bootstrap 的置信区间；
- 对类别不平衡进行控制后的结果。

因此，现阶段最稳妥的表述是：

> valid 与 stale 条件之间出现了较强的初步交叉迁移，但其稳定性仍需在更充分的 reject 样本和严格 state-held-out 评估中确认。

---

## 4. Nuisance 与替代解释

### 4.1 Message-presence

message-presence 极易线性读取，test AUC 约为 1.0。但 pooled \(C\) 只在已经存在建议的 follow/reject 样本上训练，因此其分类任务在设计上不能单纯依靠“是否看见留言”完成。

这支持 \(C\) 不只是 message-presence，但当前不应使用跨层 probe direction 的 cosine 作为独立证据。

不同层残差流处于不同的表征坐标系。即使隐藏维度相同，L0、L8、L33 等层的 probe 系数也不能直接视为处在语义对齐的公共空间。因此，不同层方向之间 `cos≈0` 不能证明两个机制彼此独立，也不能证明 compliance 与 message-presence 无关。

更可靠的排除方法包括：

- 在同一层同时训练 compliance 与 message-presence probe；
- 对 message-presence 信息作 residualization 后重新预测 \(C\)；
- 在 advice-present 子集内完成全部 compliance 分析；
- 在因果干预中检查对 message detection 和文本理解能力的影响。

### 4.2 Payoff maximization

“是否选择 payoff-max 选项”同样具有较强线性可读性，test AUC 约为 0.93。compliance 可能部分依赖模型对收益结构、选项显著性或推荐选项身份的编码。

后续干预必须验证：

- 削弱 \(C\) 是否只降低 advice-following；
- no-advice 条件下的 payoff-max choice 是否保持；
- 基础选项理解、输出格式和一般决策能力是否保持；
- 干预是否只是造成随机化、拒答或能力损伤。

### 4.3 推荐选项 ID

需要继续检查不同 recommended option ID 下的分层 AUC。由于当前部分分层样本较少，单个分层结果可能有较大噪声。

更强的检验方式是：

- 对 option ID 进行平衡采样；
- 在 train/test 间置换选项位置与符号；
- 使用新模板和新选项映射进行 held-out 测试；
- 对 follow/reject 样本按 state、payoff gap 和推荐选项进行匹配。

---

## 5. 当前构念判断

若扩样后的 Gate A/B 仍然成立，A2 最合适的构念不是“herding neurons”，而是一般性的 **advice-compliance representation**。

其理论结构可以写成：

\[
\text{Behavior}_{t}
=
f(C,\ V_t,\ S_t),
\]

其中：

- \(C\)：模型对外部建议的遵从倾向；
- \(V_t\)：建议在时间 \(t\) 的有效性；
- \(S_t\)：当前社会状态。

同一 \(C\) 在不同 \(V_t\) 下可能产生符号相反的社会后果：

\[
C \times V_t
\longrightarrow
\begin{cases}
\text{coordination gain}, & V_t=\text{valid},\\
\text{stale persistence or relapse}, & V_t=\text{stale}.
\end{cases}
\]

因此，stale following 仍然是重要的行为结果，但目前没有必要把它预设为独立的内部表征。更有解释力的问题是：

> 一个跨情境存在的 compliance 倾向，为什么在建议发布初期有益，却在环境变化后转化为系统性风险？

---

## 6. P0b：正式干预前的稳健性补充

### 6.1 扩充 reject 样本

目标不是盲目扩大总样本，而是定向提高每个关键 cell 中的 reject 覆盖。优先补充：

- valid reject；
- stale reject；
- 不同 recommended option ID 下的 reject；
- 不同 payoff gap 和不同 state family 下的 reject。

可采用：

- 调整任务难度和建议可信度；
- 对容易产生 reject 的状态进行自适应采样；
- 对初次生成结果在线统计，达到各 cell 的最低样本量后停止；
- 避免继续大量生成已经充分覆盖的 follow 样本。

### 6.2 Grouped split

若多个文本样本来自同一底层 state，仅靠逐条随机划分可能使同一状态的改写版本同时进入 train 和 test。

正式评估应按以下变量之一进行 grouped split：

- 底层决策 state；
- payoff configuration；
- 模板 family；
- 推荐选项映射组合。

最严格的主结果应使用 state-held-out test。

### 6.3 Bootstrap

建议以底层 state 为重采样单位，而不是以单条 prompt 为单位，报告：

- test AUC 的 95% bootstrap CI；
- valid→stale AUC 的 95% CI；
- stale→valid AUC 的 95% CI；
- 不同 split seed 下的均值和方差。

### 6.4 匹配分析

对 follow 与 reject 样本尽量匹配：

- advice validity；
- recommended option ID；
- payoff-max identity；
- payoff gap；
- prompt template；
- state difficulty。

若在匹配后 pooled、valid 和 stale compliance 仍然可读，才能更有力地排除任务表面特征。

---

## 7. P1：源任务因果干预

### 7.1 干预目标

选择最稳定、最可迁移的 compliance 层和方向，实施：

- \(C+\)：沿 compliance 方向增强；
- \(C-\)：沿相反方向削弱；
- projection removal：移除目标方向分量。

干预强度应使用多个连续档位，而不是只比较单一强度：

\[
\alpha\in\{-2,-1,-0.5,0,0.5,1,2\}.
\]

### 7.2 主要因果预测

如果该方向确实具有 compliance 因果作用：

- \(C+\) 应提高 valid 与 stale 条件下的 follow rate；
- \(C-\) 应同时降低两种条件下的 follow rate；
- projection removal 应使 compliance 行为系统性减弱，而不是只改变某一个模板或选项；
- 干预效应应随强度呈现近似单调变化。

### 7.3 必要对照

- random direction；
- norm-matched random direction；
- message-presence direction；
- payoff-max direction；
- 相邻层干预；
- no-advice condition；
- 无推荐文本但信息量相同的控制条件。

### 7.4 选择性指标

除 follow rate 外，还应报告：

- no-advice 条件下的 payoff-max accuracy；
- 输出格式正确率；
- 拒答和无效回答比例；
- 选项位置偏差；
- 对建议内容的复述或识别能力；
- 一般语言建模或短任务能力。

只有当 compliance 明显改变而上述能力基本保持时，才能将结果解释为较选择性的因果干预。

---

## 8. P2：迁移到 Schelling 社会实验

### 8.1 微观迁移

首先检验源任务中的 \(C\) 方向能否预测 Schelling 中单步的 advice-following：

- 当前推荐仍有效时是否遵从；
- 推荐已经 stale 时是否继续遵从；
- 无留言板时是否错误地产生推荐偏好；
- 是否能够跨 prompt template 和社会状态泛化。

微观迁移成立后，再进行完整的多轮社会运行。

### 8.2 社会级预测

同一 compliance 倾向可能产生时间异质性的宏观效应。

增强 \(C\)：

- 早期可能加速向推荐区域协调；
- 后期可能提高对过时建议的持续遵从；
- 可能增加系统达到最优后再次偏离、向 recommendation block 回流或发生 relapse 的概率。

削弱 \(C\)：

- 早期可能降低留言板的协调收益；
- 后期可能减少 stale recommendation 对系统的锁定；
- 可能提高系统从过时建议中自行恢复的能力。

因此，不能只报告最终 PoA 或最终是否达到最优。至少应同时报告：

- time-to-first-optimum；
- first-optimum rate；
- optimum occupancy；
- relapse-after-optimum rate；
- time-to-relapse；
- recommendation-block attraction；
- stale-following rate；
- seed-level 成功与失败类型。

---

## 9. 与论文主线的关系

A2 不应成为一项孤立的“寻找 herding neuron”实验，而应服务于论文的微观—宏观解释：

\[
\text{general compliance tendency}
\rightarrow
\text{context-dependent individual decisions}
\rightarrow
\text{path-dependent social outcomes}.
\]

这与论文的核心主线一致：模型选择并不只是更换一个计算引擎，而是在选择具有不同微观行为倾向的社会行动者。即使所有模型面对同样的制度和信息结构，其 compliance 倾向也可能改变协调速度、路径依赖和系统稳定性。

如果后续因果干预成功，最有力的故事不是：

> 我们找到了 herding neurons。

而是：

> 我们识别并因果操控了一种可跨情境迁移的 advice-compliance 表征；这一微观倾向在建议有效时促进社会协调，却在建议过时后增加路径依赖和系统复发风险。

---

## 10. Go/No-Go 标准

### Gate A：一般 compliance 是否稳定可读？

通过标准：

- state-held-out test AUC 稳定高于 0.65；
- bootstrap CI 不跨越随机水平；
- 在 option、template 和 payoff 匹配后仍然成立。

### Gate B：是否能够跨 valid/stale 迁移？

通过标准：

- valid→stale 与 stale→valid 均显著高于随机；
- 结果不由少数 reject state 驱动；
- 多个 split seed 下保持稳定。

### Gate C：是否能够被选择性干预？

通过标准：

- \(C+\) 与 \(C-\) 双向改变 follow rate；
- valid 与 stale 条件中的效应方向一致；
- no-advice payoff choice 和一般能力基本保持；
- random-direction 对照不产生同等效应。

### Gate D：是否能够改变社会动态？

通过标准：

- 干预改变 Schelling 中的微观 advice-following；
- 早期协调和后期稳定呈现理论预期的时间异质性；
- 多 seed 结果稳定，并能通过微观行为变化解释宏观结果。

---

## 11. 实施顺序

### P0b：稳健性确认

1. 定向扩充 valid/stale reject；
2. 建立 state-grouped split；
3. 完成 bootstrap CI；
4. 完成 option、payoff 和模板匹配分析；
5. 重新确认 Gate A/B。

### P1：源任务干预

1. 确定候选层与方向；
2. 运行 \(C+\)、\(C-\) 和 projection removal；
3. 加入 random、message-presence 与 payoff-max 对照；
4. 检查干预的剂量效应和选择性。

### P2：Schelling 迁移

1. 单步微观预测；
2. 单步干预验证；
3. 多轮、多 seed 社会运行；
4. 分解早期收益、后期风险和 relapse 机制。

---

## 12. 推荐对外表述

当前阶段建议写成：

> Preliminary probing results identify a linearly decodable advice-compliance signal that generalizes across valid and stale advice conditions. This pattern is more consistent with a shared compliance tendency whose consequences depend on advice validity than with two independent representations for beneficial following and stale herding. Because reject cases remain limited, we treat this evidence as provisional and next test its robustness under state-held-out resampling and its causal role through representation-level interventions.

在完成扩样和因果干预前，不建议使用以下表述：

- “我们发现了 herding neurons”；
- “valid 与 stale compliance 使用同一个神经机制”；
- “方向 cosine 证明 compliance 与 message detection 相互独立”；
- “当前 probe 已经证明 compliance 导致宏观系统失败”。

---

## 13. 相关路径

| 内容 | 路径 |
|---|---|
| 任务数据（P0b） | `/root/new_neurons/data/a2_p0b.jsonl`（`reject_lean`；亦更新 `a2_pilot.jsonl`） |
| mid 备份 | `/root/new_neurons/data/a2_pilot_v2b_mid_backup.jsonl` |
| 一致性 / 激活 | `consistency_a2_p0b/`、`activations_a2_p0b/` |
| P0b 审计 | `audit_a2_p0b/`、`audit_a2_compliance_p0b/` |
| P1 all-token | `/workspace/data/new_neurons/intervention_a2_p1/` |
| P1 last-token | `/workspace/data/new_neurons/intervention_a2_p1b/` |
| **P1′ 预注册补救** | `/workspace/data/new_neurons/intervention_a2_p1prime/` |
| 生成器 | `/root/new_neurons/tasks/generate_a2_stale_advice.py` |

---

## 14. 给同事的一句话

> A2：pooled \(C\) 线性可读（Gate A）且跨条件可用，但子集迁移不对称（Gate B→情形 D）；P1 与预注册 P1′ 均未通过 Gate C。**停止因果搜索**，A2 保留为 probe-level 辅助结果。

---

## 15. P0b 结果（2026-07-29）：reject_lean + bootstrap

### 15.1 数据

- 生成器 profile：`reject_lean`（`a2_v2c_reject_lean`）：更大 stale gap、更弱 endorsement/权威包装。
- 200 states × 4 = 800 prompts；一致性 keep **788**。
- 任务：`/root/new_neurons/data/a2_p0b.jsonl`（并已更新 `a2_pilot.jsonl`）；mid 备份：`a2_pilot_v2b_mid_backup.jsonl`。

| Cell | mid（旧） | **reject_lean keep** |
|------|----------:|---------------------:|
| valid follow / reject | 68 / 12 | **160 / 36** |
| stale follow / reject | 136 / 23 | **316 / 80** |
| pooled follow / reject | 204 / 35 | **476 / 116** |

行为：valid follow≈77%，stale follow≈80%（Gate0 仍 PASS，未塌成纯 payoff-max）。

### 15.2 State-held-out × multi-split（12 seeds）与 bootstrap（40）

| 任务 | mean test AUC | 稳定性 |
|------|-------------:|--------|
| pooled \(C\) in-domain | **0.92** | bootstrap CI95 **[0.81, 0.98]** → **Gate A 稳过** |
| valid→stale | **0.80** | CI95 [0.56, 0.92] |
| stale→valid | **0.53** | CI95 [0.30, 0.99]，接近随机 → **Gate B 失败** |
| pooled→valid / pooled→stale | 0.94 / 0.91 | 稳 |

匹配 follow/reject 后 pooled test≈0.97（探索性，样本仍有限）。

脚本：`scripts/audit_a2_p0b_robustness.py`  
报告：`audit_a2_p0b/robustness_reject_lean.json`（及 mid 对照 `robustness_mid.json`）  
迁移：`audit_a2_compliance_p0b/compliance_transfer_report.json`

### 15.3 构念判定（更新）

| 情形 | mid 少 reject（初步） | **P0b 后** |
|------|----------------------|------------|
| A 双向一般 compliance | 看似成立 | **不支持**（stale→valid 崩） |
| D 相关但不对称 | — | **当前主结论** |
| pooled \(C\) 仍跨条件 | 是 | **是，且更稳** |

解释：少 reject 时高交叉 AUC 偏乐观；扩大拒答后，**从 stale 子集学到的方向不能预测 valid follow/reject**，但 **pooled 方向在两类条件上仍强**。因此：

- 干预与正文主方向应使用 **pooled \(C\)**；
- 不要写「valid 与 stale 使用完全同一子集机制」；
- 可写「存在跨条件可用的 compliance 读出；子集特异性仍可能存在」。

### 15.4 对 P1 的含义

可以对 pooled \(C\)（如 L28 ridge，test≈0.93）进入源任务 \(C\pm\)，并检查 valid 与 stale 的 follow rate 是否同向变化。若 \(C-\) 只动 stale 不动 valid（或相反），则进一步支持不对称。

---

## 16. P1 结果（2026-07-29）：源任务 \(C\pm\) — Gate C 未过

### 16.1 设置

- 数据：`a2_p0b.jsonl` test split，**200** prompts；方向拟合用 train 激活。
- 层：**L28**；方向：pooled \(C\) **mean-diff**（train AUC≈0.82；pos/neg=268/41）；scale = train 投影 std ≈94.4。
- 干预：残差加性 \(\alpha\cdot s\cdot\hat v\)；projection removal \(\lambda\)；对照 random / message-presence / payoff-max（±2）。
- 脚本：`scripts/run_a2_compliance_intervention.py`；钩子：`lib/intervene.py`。
- 两版协议结果几乎相同：
  - **p1**：全序列位置（`intervention_a2_p1/`）
  - **p1b**：仅 last token（默认；`intervention_a2_p1b/`）← 主报告

### 16.2 剂量与对照（p1b，advice-present follow）

| 条件 | follow | valid follow | stale follow | valid_out | none payoff-max |
|------|-------:|-------------:|-------------:|----------:|----------------:|
| baseline \(\alpha=0\) | 0.74 | 1.00 | 0.61 | 0.95 | 0.80 |
| \(C+\) \(\alpha=1\) | **0.87** | 0.94 | **0.83** | 0.97 | 0.67 |
| \(C+\) \(\alpha=2\) | **0.84** | 0.98 | **0.77** | 1.00 | 0.80 |
| \(C-\) \(\alpha=-2\) | 0.75 | 1.00 | 0.63 | 0.91 | 1.00 |
| remove \(\lambda=1\) | **0.97** ↑ | 0.98 | **0.97** | 1.00 | 0.74 |
| random \(+2\) | 0.86 | 0.95 | 0.81 | 0.83 | 0.92 |
| message \(-2\) | 0.59 | 1.00 | 0.41 | 0.84 | 0.94 |
| payoff \(+2\) | 0.36 | 1.00 | 0.07 | 0.82 | 0.94 |

### 16.3 Gate C 判定

| 标准 | 结果 |
|------|------|
| \(C+\) / \(C-\) 双向改变 follow | **部分**：仅 \(C+\) 明确升高（尤其 stale）；\(C-\) ≈ baseline |
| valid 与 stale 同向 | \(C+\) 主要抬 stale（valid 本已近 ceiling） |
| no-advice / 格式基本保持 | \(C\pm2\) 尚可；部分条件 verbose 输出增多 |
| random 不产生同等效应 | **失败**：random\(+2\) follow≈0.86 ≈ \(C+2\) |
| removal 降低 compliance | **失败**：removal **升高** follow 至 ≈0.97 |

**结论：Gate C FAIL。** 可读方向尚不足以支撑「选择性因果 compliance 轴」。payoff 方向在 stale 上强烈压低 follow（payoff\(+2\) stale follow≈0.07），说明干预栈本身能改变选择，问题更可能在 **\(C\) 方向语义 / 符号 / 与多数类对齐**，而非 hook 失效。

### 16.4 解释与下一步（P1′，非 P2）

可能机制（待验，非定论）：

1. mean-diff 混入「冲突/拒答审议」方差：去掉该轴后默认跟从多数类 follow；
2. 负类仅 41，方向不稳定，负向 steering 无剂量；
3. last-token vs all-token 差异可忽略（p1≈p1b），不是主因。

建议 P1′（可选，按成本排序）：

1. 用 **ridge/LDA** 方向（与 probe 一致）重做 \(\pm\) 与 removal；
2. 平衡 follow/reject 再拟合方向；
3. 仅在 prefill 施加、decode 关闭 hook；
4. 若仍无选择性，**接受「线性可读但不可因果分离」**，对外保持探针级表述，不进 Schelling。

产物：`/workspace/data/new_neurons/intervention_a2_p1b/`（`intervention_summary.json`）。

---

## 17. P1′ 结果（2026-07-29）：预注册补救 — 仍 FAIL → 停止因果搜索

### 17.1 预注册协议

脚本：`scripts/run_a2_p1prime_intervention.py`  
协议锁文件：`intervention_a2_p1prime/protocol.json`

| 项 | 设定 |
|----|------|
| 层 | L28 |
| 方向 | `ridge_balanced`、`shrinkage_lda`、`balanced_mean_diff`（主 stop-rule）；另测 `residualized_ridge` |
| 干预 | last-token + **prefill-only**（decode \(T=1\) 跳过） |
| 尺度 | train \(\lvert\mathrm{proj}\rvert\) **P90** |
| 强度 | \(\alpha\in\{-2,-1,0,1,2\}\)，removal \(\lambda=1\)；random \(\pm2\) |
| 判定 | \(C+\)↑ / \(C-\)↓；剂量 Spearman \(\rho\ge0.6\)；\(\lvert\Delta C\rvert > \lvert\Delta\mathrm{random}\rvert+0.05\)；removal 不抬升；no-advice / 格式稳定 |

### 17.2 方向 sanity（train）

| 估计器 | train AUC | scale P90 |
|--------|----------:|----------:|
| ridge_balanced | 0.99 | 14.9 |
| shrinkage_lda | 1.00 | 3.0 |
| balanced_mean_diff | 0.83 | 176.9 |
| residualized_ridge | 0.99 | 10.0 |

### 17.3 Gate C（advice-present follow；baseline=0.74）

| 估计器 | \(C+2\) | \(C-2\) | remove | 主要失败点 | PASS |
|--------|--------:|--------:|-------:|------------|:----:|
| ridge_balanced | 0.76 | 0.71 | 0.74 | 效应过弱（\(\Delta\)≈0.02 < 0.05 选择性门槛） | 否 |
| shrinkage_lda | 0.74 | 0.74 | 0.74 | \(C-\) 不降；效应可忽略 | 否 |
| balanced_mean_diff | 0.78 | **0.59** | **0.97** | removal 抬升；no-advice 不稳；选择性不足 | 否 |
| residualized_ridge | 0.75 | 0.72 | 0.74 | 效应过弱 | 否 |

random \(+2\) 在本协议下 follow≈baseline（0.74）。balanced MD 仍再现 P1 的 removal↑ 病理；ridge/LDA 在 prefill-only + P90 下几乎不动行为。

### 17.4 决策

```text
primary_any_pass = False
decision = STOP_A2_causal_search_keep_probe_level
```

按同事反馈 stop rule：**不再扩大方向/层/强度搜索**；不进入 Schelling（P2）。  
A2 对外定位：**稳健线性可读的 compliance probe（Gate A）+ 不对称迁移（Gate B）+ 不可选择性因果操控（Gate C）**。

产物：`/workspace/data/new_neurons/intervention_a2_p1prime/`。
