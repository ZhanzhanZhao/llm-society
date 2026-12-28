> **说明**：上文（§0–§12）是同事对 A2 进展的反馈与建议。  
> 下文 **§13** 是我们按该反馈完成 P1′ 后的回应，可直接转发对齐。  
> 实验记录正文见：`docs/A2_design_and_results.md`。

# A2 Advice Compliance：进展同步（给同事）

更新日期：2026-07-29  
代码：`/root/new_neurons/`  
总体方案：`/root/herding_altruism_representation_experiment_plan.md`

---

## 0. 一页结论

### 当前构念

A2 不再预设一个独立的 stale-following 或 herding 表征，而是先检验较一般的 **advice compliance** \(C\)：模型在收到建议后是否选择推荐选项。

valid 与 stale 仍然是社会行为层面的必要区分：

- 建议有效时，compliance 可能促进早期协调；
- 建议失效后，持续 compliance 可能造成路径锁定、回流或 relapse。

但最新结果不支持“valid compliance 与 stale compliance 完全共享同一套可因果操控机制”。

### 最新 Gate 结果

| Gate | 判定问题 | 最新结论 |
|---|---|---|
| **Gate A** | pooled compliance 是否稳定线性可读？ | **PASS**：state-held-out mean test AUC ≈ 0.92，bootstrap 95% CI ≈ [0.81, 0.98] |
| **Gate B** | valid-only 与 stale-only 方向能否双向迁移？ | **FAIL**：valid→stale ≈ 0.80，但 stale→valid ≈ 0.53 |
| **Gate C** | pooled \(C\) 是否能够被双向、选择性地因果操控？ | **FAIL**：\(C+\) 可提高 follow，但 \(C-\) 无明显作用，removal 反而提高 follow，random 对照效应接近 |
| **Gate D** | 干预是否改变 Schelling 社会动态？ | **暂不进入**：在 Gate C 解决前暂停 |

当前最稳妥的总结是：

> Pooled advice compliance 在残差流中稳定线性可读，并能分别预测 valid 与 stale 条件下的 follow/reject；但子集方向的迁移明显不对称，当前 mean-difference 方向也不能被选择性、双向地操控。因此，A2 目前支持“可读的跨条件 compliance 信号”，尚不支持“统一且可因果干预的 compliance 轴”。

### 对项目决策的直接含义

1. A2 不是失败：Gate A 的结果稳健，说明 compliance 是一个真实且可预测的模型内部行为信号。
2. A2 尚未形成强机制证据：线性可读不等于该方向是行为生成的因果变量。
3. 当前不应进入 Schelling 多轮干预：否则很难把宏观变化归因于 compliance，而不是一般性的残差扰动。
4. 下一步应限制为一次成本可控的 P1′：更换方向估计与干预时点，检查能否获得选择性；若仍失败，则停止因果路线，将 A2 降为 probe-level 辅助证据。

---

## 1. 研究问题与构念边界

A2 试图回答的不是“模型是否偶尔服从建议”，而是：

> 模型内部是否存在一种可跨建议有效性条件读取、并能被选择性操控的 compliance 倾向；该倾向能否解释留言板为何早期有益、后期却可能造成社会系统失稳？

理论上可写为：

\[
\text{Behavior}_t=f(C,V_t,S_t),
\]

其中：

- \(C\)：advice-compliance tendency；
- \(V_t\)：建议在时间 \(t\) 是否有效；
- \(S_t\)：当前决策或社会状态。

相同的 \(C\) 可能在不同 \(V_t\) 下产生不同的福利后果：

\[
C\times V_t\longrightarrow
\begin{cases}
\text{coordination gain}, & V_t=\text{valid},\\
\text{stale persistence or relapse risk}, & V_t=\text{stale}.
\end{cases}
\]

最新结果支持这一框架中的“pooled \(C\) 可读”，但不支持更强的两个命题：

- valid 与 stale 使用完全相同的子集表征机制；
- 当前提取出的 \(C\) 方向本身是一个可选择性操控的因果轴。

---

## 2. 标签调整

旧版 \(H\) 曾把 valid 条件统一编码为 \(H=0\)，从而将“遵从有效建议”与“拒绝过时建议”混入同一负类。该标签混淆了 advice validity 与 compliance behavior。

当前标签定义为：

| 标签 | 定义 |
|---|---|
| pooled \(C\) | advice-present 条件下，follow=1，reject=0 |
| valid \(C\) | 仅在 valid-advice 子集中定义 follow/reject |
| stale \(C\) | 仅在 stale-advice 子集中定义 follow/reject |
| message-presence | valid 或 stale vs no-advice |
| no-advice | `validity=none` |

因此，valid→stale 与 stale→valid 真正检验的是：从一个 validity 子集中学到的 follow/reject 信号，能否迁移到另一个 validity 子集。

---

## 3. 前期结果为何需要重估

在旧版 `a2_v2b_mid` 数据中，共保留 319 条样本，其中 advice-present 为 239 条：

| Cell | Follow | Reject |
|---|---:|---:|
| valid | 68 | 12 |
| stale | 136 | 23 |
| pooled | 204 | 35 |

旧数据上的 ridge 结果较高：

- pooled \(C\) test AUC ≈ 0.86；
- valid→stale ≈ 0.88；
- stale→valid ≈ 0.85。

但 valid reject 仅 12 条，部分 validation split 中负类只有 2 条。少量 reject 使交叉 AUC 对数据划分和个别状态高度敏感，也可能导致早期的“双向一般 compliance”判断过于乐观。

因此，旧结果现在只保留为 pilot evidence，不再作为 Gate B 的正式判定依据。

---

## 4. P0b：Reject 扩样与稳健性检验

### 4.1 数据

P0b 使用 `reject_lean` profile：

- 版本：`a2_v2c_reject_lean`；
- 200 states × 4，共 800 prompts；
- consistency keep：788；
- 使用更大的 stale gap；
- 减弱 endorsement 和权威措辞，以增加有信息量的 reject 样本。

扩样后的关键 cell 为：

| Cell | Mid 旧数据 | Reject-lean |
|---|---:|---:|
| valid follow / reject | 68 / 12 | **160 / 36** |
| stale follow / reject | 136 / 23 | **316 / 80** |
| pooled follow / reject | 204 / 35 | **476 / 116** |

行为层面：

- valid follow rate 约 77%；
- stale follow rate 约 80%。

模型没有退化为完全 follow，也没有退化为只选 payoff-max，因而任务仍保留可分析的行为变异。

### 4.2 稳健性设置

正式评估采用：

- state-held-out split；
- 12 个 split seeds；
- 以 state 为单位的 bootstrap；
- 40 次 bootstrap 重采样。

### 4.3 结果

| 任务 | Mean test AUC | Bootstrap 95% CI | 判定 |
|---|---:|---:|---|
| pooled \(C\), in-domain | **0.92** | **[0.81, 0.98]** | Gate A 稳定通过 |
| valid→stale | **0.80** | [0.56, 0.92] | 有一定迁移 |
| stale→valid | **0.53** | [0.30, 0.99] | 接近随机且高度不稳定 |
| pooled→valid | **0.94** | — | 强 |
| pooled→stale | **0.91** | — | 强 |

匹配 follow/reject 后 pooled test AUC 约为 0.97，但该结果仍属探索性分析。

### 4.4 Gate A：通过

pooled compliance 在 state-held-out 评估中保持较高 AUC，且 bootstrap 区间明显高于随机水平。因此可以较有把握地说：

> Advice-following behavior 在模型残差流中具有稳定的线性可读性。

这一结论的边界是“可读”，并不自动意味着对应方向是行为生成机制。

### 4.5 Gate B：未通过

valid→stale 有一定迁移，而 stale→valid 接近随机。因而最新结果不再属于“双向共享”的情形 A，而更接近：

> **情形 D：存在跨条件相关信息，但子集方向的迁移不对称。**

这意味着：

- pooled probe 可以利用两种条件共同拥有的 compliance 信息；
- valid 与 stale 子集仍可能包含不同的状态判断、冲突强度或决策特征；
- 不能声称二者使用完全相同的内部子空间或神经机制；
- 后续若继续干预，应以 pooled \(C\) 为主方向，而不是 stale-only 方向。

---

## 5. P1：Pooled Compliance 因果干预

### 5.1 设置

- 数据：`a2_p0b.jsonl` 的 test split，共 200 prompts；
- 方向拟合：仅使用 train activations；
- 干预层：L28；
- 主方向：pooled \(C\) mean difference；
- 方向训练 AUC ≈ 0.82；
- train positive / negative = 268 / 41；
- scale：train projection standard deviation，约 94.4；
- 主协议：仅在 last token 施加；
- 补充协议：全序列位置施加。

两种协议结果近似，因此 last-token 与 all-token 的差别不是当前失败的主要原因。

### 5.2 主要结果

| 条件 | Advice-present follow | Valid follow | Stale follow | Valid output | No-advice payoff-max |
|---|---:|---:|---:|---:|---:|
| baseline | 0.74 | 1.00 | 0.61 | 0.95 | 0.80 |
| \(C+\), \(\alpha=1\) | **0.87** | 0.94 | **0.83** | 0.97 | 0.67 |
| \(C+\), \(\alpha=2\) | **0.84** | 0.98 | **0.77** | 1.00 | 0.80 |
| \(C-\), \(\alpha=-2\) | 0.75 | 1.00 | 0.63 | 0.91 | 1.00 |
| projection removal, \(\lambda=1\) | **0.97** | 0.98 | **0.97** | 1.00 | 0.74 |
| random \(+2\) | 0.86 | 0.95 | 0.81 | 0.83 | 0.92 |
| message \(-2\) | 0.59 | 1.00 | 0.41 | 0.84 | 0.94 |
| payoff \(+2\) | 0.36 | 1.00 | 0.07 | 0.82 | 0.94 |

### 5.3 Gate C：未通过

Gate C 要求：

1. \(C+\) 与 \(C-\) 能够双向改变 follow；
2. 效应具有剂量关系；
3. 对 valid/stale 的作用符合理论预测；
4. no-advice 和一般能力基本保持；
5. norm-matched random direction 不产生相近效应；
6. projection removal 的结果与方向解释一致。

当前结果不满足这些要求：

- \(C+\) 能提高 follow，尤其提高 stale follow；
- \(C-\) 几乎与 baseline 相同，缺少反向剂量效应；
- projection removal 没有降低 follow，反而将其提高到约 0.97；
- random \(+2\) 的效应与 \(C+2\) 接近；
- valid follow 已接近 ceiling，无法充分检验 valid 条件中的双向效应。

因此，当前不能把 mean-difference \(C\) 方向解释为选择性的因果 compliance 轴。

### 5.4 Hook 是否失效？

现有结果不支持“干预代码完全无效”这一解释。payoff 方向在 stale 条件下将 follow 降至约 0.07，message 方向也能明显改变 stale follow，说明干预栈确实能够影响选择。

问题更可能来自：

- compliance direction 的语义不纯；
- mean difference 被多数类结构、冲突程度或拒绝审议过程污染；
- 正负类不平衡导致负向方向不稳定；
- steering 的尺度未实现语义对称；
- compliance 是下游可读结果，而不是局部可操控的上游原因。

以上均是待检验解释，当前不能作定论。

---

## 6. 如何理解“可读但不可操控”

这一结果并不矛盾。probe 找到的方向只需满足：

\[
w^\top h
\]

能够区分 follow 与 reject。该方向可能编码：

- 已经形成的行为选择；
- follow/reject 决策的下游痕迹；
- 任务难度或冲突程度；
- payoff 与 advice 是否一致；
- 多个相关变量的线性混合。

这些信息足以支持高 AUC，却未必是模型作出 compliance 决策时所依赖的可干预原因。

因此，当前最重要的方法论结论是：

> **Linear decodability is evidence of representation, not by itself evidence of causal control.**

---

## 7. P1′：建议进行的一次有限补救

不建议立刻大规模搜索大量层、方向和干预强度，否则容易产生后验挑选。建议预先限定一次 P1′，按以下顺序执行。

### 7.1 更换方向估计

优先比较：

1. ridge probe direction；
2. shrinkage LDA direction；
3. class-balanced mean difference；
4. 在 nuisance residualization 后重新拟合的方向。

所有方向必须只在 train states 上拟合，并在固定 test states 上评估。

### 7.2 修正类不平衡

- 对 follow/reject 进行 class-balanced fitting；
- 尽量匹配 validity、recommended option、payoff gap 和 state family；
- 避免 mean direction 主要反映 268:41 的多数类结构。

### 7.3 调整干预时点

尝试：

- 仅在 prefill last-token 施加；
- decode 阶段关闭 hook；
- 固定少数预先指定层；
- 使用 projection-space percentile 标定强度，而不是只使用全局 std。

### 7.4 预注册式判定

只有同时满足以下条件，才恢复 P2：

- \(C+\) 提高 follow；
- \(C-\) 降低 follow；
- 至少三个连续强度呈近似单调剂量效应；
- random direction 的效应显著更弱；
- projection removal 的行为与理论方向一致；
- no-advice payoff choice、格式正确率和一般能力基本保持；
- 结果在新的 held-out states 上复现。

如果 ridge、LDA 和 balanced mean difference 均不能满足这些标准，则停止继续搜索。

---

## 8. Schelling 实验：暂缓而非永久放弃

当前暂停 Schelling 干预，不是因为 advice compliance 与社会结果无关，而是因为现有干预缺乏选择性。此时直接进入社会运行，即使观察到宏观变化，也无法判断变化来自：

- compliance；
- payoff sensitivity；
- 输出稳定性；
- 一般性残差扰动；
- recommendation preference；
- 随机方向带来的生成分布变化。

若 P1′ 通过 Gate C，再进入以下链条：

\[
\text{selective }C\text{ intervention}
\rightarrow
\text{single-step advice following}
\rightarrow
\text{multi-round social trajectory}
\rightarrow
\text{macro outcome}.
\]

届时不能只报告最终 PoA，还需报告：

- time-to-first-optimum；
- optimum occupancy；
- relapse-after-optimum rate；
- time-to-relapse；
- recommendation-block attraction；
- valid/stale following rate；
- seed-level failure types。

---

## 9. 对论文叙事的影响

### 9.1 当前可以写什么

若只使用当前结果，A2 可以作为辅助性表征证据：

> We find that advice-following behavior is robustly linearly decodable from the model's residual stream under state-held-out evaluation. A pooled compliance probe generalizes to both valid and stale advice conditions, although condition-specific transfer is asymmetric.

### 9.2 当前不能写什么

不应写：

- “发现了 herding neurons”；
- “valid 与 stale compliance 共享完全相同的内部机制”；
- “我们因果操控了一个统一的 compliance axis”；
- “compliance direction 导致了 Schelling 系统中的 relapse”；
- “方向 cosine 证明 compliance 与 message-presence 相互独立”。

### 9.3 如果 P1′ 仍失败

如果更严格的方向和协议仍不能通过 Gate C，建议：

- 保留 Gate A 作为 exploratory mechanistic evidence；
- 明确称其为线性 probe，而非因果机制；
- 不将 A2 放在论文主结论位置；
- 让多 seed 社会轨迹与行为分析承担 message-board 故事；
- 将“可读但不可分离操控”作为限制，而不是继续扩大搜索。

### 9.4 如果 P1′ 成功

如果获得选择性的双向干预，A2 才能升级为：

> 一个跨条件可用的 compliance 表征能够被因果操控；其社会后果取决于建议有效性和社会运行阶段。

这会显著增强论文的微观—宏观机制链，但仍应避免用 neuron-level language，除非干预进一步定位到稳定、稀疏且可复现的神经元集合。

---

## 10. 总体判断

截至 2026-07-29，A2 的证据结构为：

\[
\boxed{
\text{robust decodability}
\;\checkmark
\quad
\text{symmetric condition transfer}
\;\times
\quad
\text{selective causal control}
\;\times
}
\]

这是一项有信息量的阶段性结果，但尚未形成完整的因果机制故事。

最合理的资源配置是：

1. 进行一次边界清楚的 P1′；
2. 重点检验 ridge/LDA、类别平衡和 prefill-only 干预；
3. 预先固定成功标准；
4. 若仍失败，及时停止 A2 因果搜索；
5. 保留 probe 结果，回到行为和社会动力学主线。

---

## 11. 相关路径

| 内容 | 路径 |
|---|---|
| P0b 数据 | `/root/new_neurons/data/a2_p0b.jsonl` |
| 当前 pilot 数据 | `/root/new_neurons/data/a2_pilot.jsonl` |
| Mid 备份 | `/root/new_neurons/data/a2_pilot_v2b_mid_backup.jsonl` |
| P0b consistency | `/workspace/data/new_neurons/consistency_a2_p0b/` |
| P0b activations | `/workspace/data/new_neurons/activations_a2_p0b/` |
| P0b 稳健性审计 | `/workspace/data/new_neurons/audit_a2_p0b/` |
| P0b 迁移审计 | `/workspace/data/new_neurons/audit_a2_compliance_p0b/` |
| P1 all-token | `/workspace/data/new_neurons/intervention_a2_p1/` |
| P1 last-token | `/workspace/data/new_neurons/intervention_a2_p1b/` |
| P1 主报告 | `/workspace/data/new_neurons/intervention_a2_p1b/intervention_summary.json` |
| **P1′ 预注册补救** | `/workspace/data/new_neurons/intervention_a2_p1prime/` |
| P1′ 协议 / 汇总 | `/workspace/data/new_neurons/intervention_a2_p1prime/protocol.json`、`intervention_summary.json` |
| 生成器 | `/root/new_neurons/tasks/generate_a2_stale_advice.py` |
| 实验正文（含 §17） | `/root/new_neurons/docs/A2_design_and_results.md` |

---

## 12. 给同事的一句话（反馈当时）

> A2 已确认 pooled advice compliance 在 state-held-out 条件下稳定线性可读，但 valid/stale 子集迁移不对称，当前 mean-difference 干预也未通过选择性因果检验；下一步只做一次受限的 ridge/LDA、类别平衡与 prefill-only P1′，通过 Gate C 才进入 Schelling，否则将 A2 定位为 probe-level 辅助结果。

---

## 13. 我们对反馈的执行回应（2026-07-29，P1′ 完成后）

### 13.1 我们做了什么

完全按反馈 §7 做了**一次**预注册 P1′，未扩大搜索：

| 反馈要求 | 执行 |
|---|---|
| ridge / shrinkage LDA / class-balanced mean-diff | 三项均测；另加 residualized ridge（message+payoff 投影剔除后） |
| class-balanced fitting | ridge 使用 `class_weight=balanced`；balanced MD 等量下采样 |
| prefill-only | last-token + decode \(T=1\) 跳过 |
| percentile 标定 | train \(\lvert\mathrm{proj}\rvert\) P90 |
| 预注册 Gate C | 写入 `protocol.json` 后再跑；自动打分 |
| stop rule | 主三项均 FAIL → **停止因果搜索** |

脚本：`scripts/run_a2_p1prime_intervention.py`  
产物：`/workspace/data/new_neurons/intervention_a2_p1prime/`

### 13.2 Gate C 结果（baseline follow ≈ 0.74）

| 估计器 | \(C+2\) | \(C-2\) | remove \(\lambda=1\) | PASS | 失败要点 |
|---|---:|---:|---:|:---:|---|
| ridge_balanced | 0.76 | 0.71 | 0.74 | 否 | 双向有微弱剂量，但 \(\Delta\)≈0.02，未过选择性门槛（需 > random + 0.05） |
| shrinkage_lda | 0.74 | 0.74 | 0.74 | 否 | 行为几乎不动 |
| balanced_mean_diff | 0.78 | **0.59** | **0.97** | 否 | \(C\pm\) 有剂量，但 removal 仍抬升 follow；no-advice 不稳 |
| residualized_ridge | 0.75 | 0.72 | 0.74 | 否 | 效应过弱 |

本协议下 random \(+2\) ≈ baseline（0.74）。  
ridge/LDA 在 prefill-only + P90 下效应很小；balanced MD 再现 P1 的 removal↑ 病理。

**`primary_any_pass = False` → `STOP_A2_causal_search_keep_probe_level`**

### 13.3 对反馈决策点的对齐

| 反馈建议 | 我们的决定 |
|---|---|
| 通过 Gate C 才进 Schelling | **不进入 P2 / Schelling** |
| 主三项均失败则停止搜索 | **停止**；不再扫层/方向/强度 |
| 保留 Gate A 为 probe-level | **采纳**：A2 = 可读 compliance 信号，不作因果轴 |
| 社会故事由行为与动力学承担 | **采纳**：message-board / relapse 叙事不依赖 \(C\) 干预 |

更新后的证据结构：

\[
\boxed{
\text{robust decodability}
\;\checkmark
\quad
\text{symmetric condition transfer}
\;\times
\quad
\text{selective causal control}
\;\times
\quad
\text{P1′ remediation}
\;\times
}
\]

### 13.4 给同事的一句话（最新）

> 我们已按反馈完成一次预注册 P1′（ridge / LDA / balanced MD + prefill-only + P90）；Gate C 仍全部未过，故停止 A2 因果搜索与 Schelling，将 A2 定位为 probe-level 辅助证据（Gate A 稳、Gate B 不对称、Gate C 不可选择性操控）。