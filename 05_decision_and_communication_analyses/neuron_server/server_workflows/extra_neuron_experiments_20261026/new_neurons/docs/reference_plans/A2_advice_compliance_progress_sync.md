# A2 Advice Compliance：进展同步（给同事）

更新日期：2026-07-28  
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

| Gate | 判定标准 | 当前结果 |
|---|---|---|
| **Gate A** | pooled \(C\) 在验证集选层后，test AUC ≥ 0.65，且不能退化为 message-presence | **初步通过**：ridge test AUC ≈ **0.86** |
| **Gate B** | valid 与 stale 条件之间能够交叉迁移 | **初步通过**：valid→stale ≈ **0.88**；stale→valid ≈ **0.85** |
| **对应情形** | 原方案第 9.2 节 | **情形 A：存在较一般的 compliance 信号，双向迁移成立** |

当前结果支持以下工作假设：

> 模型中存在跨 valid 与 stale 条件泛化的 advice-compliance 表征。valid compliance 与 stale compliance 暂时不需要被理解为两套相互独立的内部机制；同一 compliance 倾向的社会效应可能主要由建议在当前状态下是否仍然有效所调节。

不过，目前只能将 Gate A/B 视为**初步通过**，而不能视为最终确认。核心原因是 reject 样本仍然偏少，部分结果的方差和数据划分敏感性尚未得到充分估计。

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
| **P0b** | 扩充 reject 样本；完成 grouped split、匹配分析和 state-level bootstrap |
| **P1** | 在源任务上实施 \(C+\)、\(C-\) 与 projection removal，并加入 no-advice、random-direction 等对照 |
| **P2** | 检验 \(C\) 向 Schelling 决策的微观迁移，再开展多 seed 社会实验 |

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
| 任务数据 | `/root/new_neurons/data/a2_pilot.jsonl`（`a2_v2b_mid`） |
| 一致性结果 | `/root/new_neurons/.../consistency/` |
| 激活文件 | `/root/new_neurons/.../activations/a2_resid.pt` |
| 旧方向 | `/root/new_neurons/.../directions/` |
| 本阶段审计 | `/workspace/data/new_neurons/audit_a2_compliance/` |
| 生成器 | `/root/new_neurons/tasks/generate_a2_stale_advice.py` |

---

## 14. 给同事的一句话

> A2 的 pooled compliance 已表现出较强线性可读性，valid↔stale 也出现双向迁移，因而当前证据更支持“一般 compliance + validity 调节后果”的解释；但 reject 样本仍少，下一步应先用定向扩样、state-held-out split 和 bootstrap 稳固 Gate A/B，再进入 \(C\pm\) 因果干预和 Schelling 多 seed 社会实验。
