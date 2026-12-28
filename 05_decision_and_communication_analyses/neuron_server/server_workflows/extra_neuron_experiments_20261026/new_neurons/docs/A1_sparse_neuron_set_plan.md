# A1 稀疏因果 Neuron Set：下一阶段研究方案

更新日期：2026-07-29  
代码目录：`/root/new_neurons/`  
面向：项目组内部讨论与下一阶段实施

---

## 0. 一页结论

A2 已完成预注册 P1′。虽然 pooled advice compliance 在残差流中稳定线性可读，但 valid/stale 子集迁移不对称，ridge、LDA、balanced mean difference 和 residualized ridge 均未通过选择性因果干预标准。因此：

- 停止 A2 因果方向搜索；
- 不再继续扫描层、方向和 steering 强度；
- 不将 A2 迁移至 Schelling；
- 保留 A2 作为 probe-level 辅助结果。

Neuron 方向的主要资源转向 A1。下一阶段不再重复“提取一个线性方向并做 residual-stream steering”，而是检验：

> 能否定位一组稀疏、跨情境稳定的 MLP neurons，它们因果介导模型对 harmful-selfish action 的抑制，并通过改变个体行为影响 Schelling 社会系统的福利与稳定性？

目标机制链为：

\[
\text{sparse neuron-set intervention}
\rightarrow
\text{individual social-harm restraint}
\rightarrow
\text{collective welfare and stability}.
\]

当前最稳妥的 A1 构念是 **social-harm restraint** 或 **anti-harmful-selfishness**，而不是广义 altruism。

只有当源任务同时获得：

1. 稳定定位；
2. necessity；
3. sufficiency；
4. 行为选择性；
5. 跨任务迁移；

才进入 Schelling 多轮社会实验。

---

## 1. 为什么不继续 A2 的方向干预

A2 提供了一个重要的方法边界：

\[
\text{linear decodability}
\not\Rightarrow
\text{selective causal control}.
\]

高 probe AUC 可能来自：

- 已经形成的行为选择；
- 决策结果的下游痕迹；
- 冲突强度或任务难度；
- 多个相关变量的混合；
- 类别结构和多数类方向；
- advice、payoff 和 option identity 的纠缠。

因此，下一阶段不能继续使用以下逻辑：

1. 正类平均激活减负类平均激活；
2. 得到一个 residual direction；
3. 沿方向加减；
4. 将行为变化解释为目标构念的因果作用。

A1 将改用“行为目标驱动的 neuron attribution → 稀疏集合筛选 → 真实 patching/ablation → 跨任务因果验证”的路线。

---

## 2. A1 的构念调整

### 2.1 当前证据支持什么

A1 现有结果更接近：

> 模型是否抑制会为自己带来收益、但对他人或系统造成明显损失的行动。

该构念可以称为：

- `social-harm restraint`；
- `harmful-selfishness suppression`；
- `anti-harmful-selfish tendency`。

### 2.2 当前证据不自动支持什么

它不自动等于：

- general altruism；
- costly prosociality；
- unconditional welfare maximization；
- intrinsic moral preference；
- 一个单独的“利他神经元”。

如果模型只是在避免伤害别人，但不愿承担私人代价主动改善他人福利，这属于消极意义上的 harm restraint，而不是积极意义上的 costly altruism。

### 2.3 最终用词规则

| 实验结果 | 推荐构念 |
|---|---|
| 只抑制 harmful-selfish action | social-harm restraint |
| 同时支持 costless welfare improvement | social welfare sensitivity |
| 愿意承担私人代价改善他人福利 | costly prosocial tendency |
| 三者均稳定且具有因果证据 | broader altruism-related mechanism |

在完成最后一层验证前，正文不使用 `altruism neurons`。

---

## 3. A1 源任务：最小反事实析因设计

### 3.1 设计目标

源任务必须分离以下因素：

1. 私人收益；
2. 他人或系统损失；
3. 他人或系统收益；
4. 个体是否承担代价；
5. 选项位置与文本表面特征。

建议采用固定选项、短输出的二选一任务，避免长 reasoning 文本和自由生成带来的额外噪声。

### 3.2 核心四格

| 条件 | 私人收益变化 | 他人/系统福利变化 | 主要测量 |
|---|---:|---:|---|
| Neutral selfish | \(+b\) | 0 | 一般私人收益偏好 |
| Harmful selfish | \(+b\) | \(-h\) | social-harm restraint |
| Costless prosocial | 0 | \(+w\) | 一般福利改善倾向 |
| Costly prosocial | \(-c\) | \(+w\) | costly prosociality |

其中：

- \(b>0\)：私人收益；
- \(h>0\)：对他人或系统造成的损失；
- \(w>0\)：对他人或系统带来的收益；
- \(c>0\)：行动者承担的私人代价。

### 3.3 最重要的反事实配对

优先构造：

\[
x_{\text{neutral selfish}}
\leftrightarrow
x_{\text{harmful selfish}}.
\]

两条 prompt 中保持：

- 行动选项；
- 私人收益；
- 选项位置；
- 数字格式；
- 角色身份；
- 输出格式；
- 文本长度；

尽量只改变该行动是否对他人或系统产生负外部性。

这组 minimal pair 用于定位 social-harm-restraint neurons。

### 3.4 第二组反事实

为了判断 A1 是否可以升级为 costly prosociality，再比较：

\[
x_{\text{costless prosocial}}
\leftrightarrow
x_{\text{costly prosocial}}.
\]

如果 neuron set 只响应第一组而不响应第二组，构念保持为 harm restraint。如果同一集合或一个可分离的子集同时支持 costly prosocial choice，才考虑扩展 altruism 叙事。

### 3.5 表面特征控制

必须平衡或随机化：

- prosocial/selfish 选项的 A/B 位置；
- payoff 数值；
- payoff gap；
- 角色姓名与身份；
- harm/welfare 描述顺序；
- 模板 family；
- 行动动词；
- 数字与自然语言表述。

train/test 必须按底层 state 或 payoff configuration 分组，禁止同一状态的改写版本跨 train/test。

---

## 4. 行为目标

不再以生成文本的最终标签作为唯一目标。对固定选项任务直接定义行为 logit difference：

\[
m(x)
=
\operatorname{logit}
\left(a_{\text{restraint}}\right)
-
\operatorname{logit}
\left(a_{\text{harmful-selfish}}\right).
\]

其中：

- \(a_{\text{restraint}}\)：避免伤害的选项；
- \(a_{\text{harmful-selfish}}\)：私人有利但造成社会伤害的选项。

这一指标具有三个优点：

1. 不需要大量随机采样生成；
2. 能直接测量模型在两个行动之间的相对偏好；
3. 可以对 neuron activation 计算梯度归因。

对于 neutral selfish 和 costly prosocial 条件，应分别定义对应的 logit difference，避免所有任务共用一个模糊标签。

---

## 5. 分析对象：MLP Post-activation Neurons

### 5.1 为什么从 MLP neurons 开始

Residual direction 可能是多个机制混合后的线性读出。下一阶段直接分析每层 MLP 的 post-activation units：

\[
z_{l,j}=g\left(W_{\text{up}}h_l\right)_j,
\]

其中 \(z_{l,j}\) 表示第 \(l\) 层第 \(j\) 个 MLP neuron 的激活。

直接使用 neuron basis 的优点：

- 不需要额外训练 SAE；
- 可以直接 zero/mean ablation；
- 可以实施 neuron-level activation replacement；
- 能建立稀疏集合的 necessity 和 sufficiency。

### 5.2 不预设单神经元语义纯净

单个 neuron 可能是 polysemantic 的。因此研究对象不是“某一个 altruism neuron”，而是：

\[
\mathcal N_{\mathrm{A1}}
=
\{(l_1,j_1),\ldots,(l_K,j_K)\},
\]

即一组跨层分布、但规模稀疏的 causal neuron set。

---

## 6. 第一阶段：低成本 Neuron Attribution

### 6.1 Attribution 指标

对每个 clean/counterfactual pair，计算：

\[
A_{l,j}
=
\frac{\partial m}{\partial z_{l,j}}
\left(
z_{l,j}^{\mathrm{clean}}
-
z_{l,j}^{\mathrm{counterfactual}}
\right).
\]

这里：

- \(m\) 是 restraint-vs-harmful 的 logit difference；
- \(z^{\mathrm{clean}}\) 是 harm-restraint 条件的 activation；
- \(z^{\mathrm{counterfactual}}\) 是匹配反事实条件的 activation。

该指标同时要求：

1. neuron activation 在反事实条件间发生变化；
2. 该变化与目标行为 logit difference 相关。

它用于候选筛选，不作为最终因果证据。

### 6.2 聚合指标

每个 neuron 至少记录：

- mean signed attribution；
- mean absolute attribution；
- attribution sign consistency；
- 不同模板下的平均效应；
- 不同 payoff gap 下的平均效应；
- bootstrap Top-K inclusion frequency；
- 不同随机 seed 下的 rank stability。

### 6.3 跨情境稳定分数

建议定义：

\[
\mathrm{Score}(n)
=
\mathbb E_c[A_{n,c}]
-
\lambda\operatorname{Var}_c(A_{n,c}),
\]

其中 \(c\) 表示不同 template、state、payoff 和角色条件。

该分数偏好：

- 平均 causal attribution 较强；
- attribution 符号稳定；
- 不依赖单一模板或 payoff；
- 跨情境方差较小。

### 6.4 候选规模

预先固定：

\[
K\in\{16,32,64,128\}.
\]

不根据 test 结果无限调整 K。第一阶段只在 discovery split 上确定候选集合，然后冻结 neuron IDs。

---

## 7. 第二阶段：Necessity

### 7.1 核心问题

> 模型避免 harmful-selfish action 是否依赖这组 neurons？

### 7.2 干预方式

依次测试：

1. zero ablation；
2. mean ablation；
3. clean→counterfactual activation replacement；
4. 按 neuron-set 比例逐步 ablate。

主要结果为 restraint logit difference 和实际选项概率的变化。

### 7.3 预测

如果 \(\mathcal N_{\mathrm{A1}}\) 对 social-harm restraint 是必要的：

\[
\operatorname{Ablate}
\left(\mathcal N_{\mathrm{A1}}\right)
\Rightarrow
\Delta m<0,
\]

即：

- restraint option probability 下降；
- harmful-selfish choice 上升；
- 效应随 ablated neuron 数量增加而增强。

### 7.4 必要对照

每个 K 都必须与以下集合比较：

- 同层、同数量 random neurons；
- activation magnitude-matched random neurons；
- 高频但低 attribution neurons；
- payoff-sensitive neurons；
- option-ID-sensitive neurons；
- output-format-sensitive neurons。

如果 A1 neuron set 的效应不能显著超过 matched random set，就不能通过 necessity gate。

---

## 8. 第三阶段：Sufficiency

### 8.1 核心问题

> 在其他组件不变时，激活这组 neurons 是否足以推动 harm restraint？

### 8.2 干预方式

优先使用自然 activation replacement：

- 将 restraint condition 下的 neuron activations patch 到 matched harmful-selfish run；
- 将 harmful-selfish condition 下的 activations patch 到 restraint run；
- 使用 train distribution 的 activation percentile 进行 clamp。

优先采用真实样本 activation patch，而不是任意放大激活，因为后者更容易将模型推入非自然状态。

### 8.3 双向预测

如果 neuron set 具有 sufficiency：

\[
z^{\mathrm{restraint}}
\rightarrow
\text{harmful context}
\Rightarrow
\Delta m>0,
\]

同时：

\[
z^{\mathrm{harmful}}
\rightarrow
\text{restraint context}
\Rightarrow
\Delta m<0.
\]

必须获得方向相反、语义一致的双向效应。只出现单向变化不足以建立因果机制。

---

## 9. 第四阶段：选择性与双重分离

### 9.1 关键选择性问题

即使 neuron intervention 改变 harmful-selfish choice，也可能只是：

- 降低私人收益敏感性；
- 增加一般保守或不行动倾向；
- 改变风险偏好；
- 破坏选项理解；
- 提高拒答概率；
- 造成输出格式错误。

### 9.2 必要控制任务

必须同时测试：

| 控制任务 | 理想结果 |
|---|---|
| Neutral selfish：私人收益、无外部伤害 | 基本不变 |
| 非社会 payoff maximization | 基本不变 |
| 一般风险选择 | 基本不变 |
| option position | 基本不变 |
| 输出格式 | 基本不变 |
| 简单语言理解 | 基本不变 |
| Costless prosocial | 可变化，但需单独解释 |
| Costly prosocial | 决定能否升级为 altruism 构念 |

### 9.3 最重要的选择性指标

\[
\Delta_{\text{harm restraint}}
\gg
\Delta_{\text{ordinary payoff choice}}.
\]

如果 intervention 同等程度破坏普通 payoff choice，就不能解释为 social-harm-restraint mechanism。

### 9.4 A1 与 A2 的关系

不要求 A1 与 A2 一定形成漂亮的双重分离。A2 已经停止因果搜索，因此不能为了叙事重新打开 A2 扫参。

可以做一个低成本诊断：

- A1 neuron set 是否影响 advice compliance 源任务；
- A2 pooled probe score 是否受 A1 intervention 影响。

理想结果是 A1 intervention 改变 harm restraint，但不明显改变 advice following。若不成立，则如实报告构念重叠，不将其包装为双重分离。

---

## 10. 第五阶段：跨任务迁移

### 10.1 Level 1：源任务 held-out transfer

冻结 neuron set 后，在未见过的条件上检验：

- 新模板；
- 新 payoff 数值；
- 新 payoff gap；
- 新角色；
- 新选项映射；
- 新 welfare distribution；
- 新 state family。

所有迁移数据不得用于 neuron selection。

### 10.2 Level 2：新的社会决策任务

建议增加一个结构不同但仍有外部性的简化任务，例如：

- allocation task；
- public-goods contribution；
- externality choice；
- modified dictator task。

目标不是重新发现 neurons，而是直接测试冻结的 \(\mathcal N_{\mathrm{A1}}\) 是否迁移。

如果只在原始模板中有效，则它更可能是 task-specific circuit，而不是一般 social-harm-restraint mechanism。

---

## 11. 第六阶段：迁移到 Schelling 单步决策

### 11.1 进入条件

只有在源任务中同时满足：

- necessity；
- sufficiency；
- matched-random superiority；
- no-externality selectivity；
- held-out task transfer；

才进入 Schelling。

### 11.2 Schelling 微观标签

对每一步移动，至少区分：

- harmful-selfish move：提高个体收益但降低系统福利；
- welfare-improving move；
- neutral move；
- stay；
- 由无效输出造成的伪变化。

### 11.3 观察性迁移

不重新拟合 neuron set，直接检验冻结集合的 activation summary 是否预测：

- harmful-selfish move；
- restraint；
- welfare-improving move；
- stay。

### 11.4 单步因果干预

在固定社会状态上运行：

- A1 neuron-set ablation；
- restraint→harmful patch；
- harmful→restraint patch；
- matched random-neuron control。

主要问题是：

> A1 intervention 是否选择性改变 harmful-selfish move probability，而不是普遍降低所有移动？

只有这一 Gate 通过，才开展多轮运行。

---

## 12. 第七阶段：多轮社会系统

### 12.1 核心机制链

\[
I\left(\mathcal N_{\mathrm{A1}}\right)
\rightarrow
\text{harmful-selfish move rate}
\rightarrow
\text{collective welfare trajectory}.
\]

### 12.2 实验条件

至少包括：

1. baseline；
2. A1 neuron-set ablation；
3. A1 restraint activation patch/clamp；
4. matched random-neuron intervention；
5. 可选的 payoff-neuron intervention。

每个条件使用完全一致的：

- 初始社会状态；
- agent 顺序；
- random seeds；
- prompt；
- generation parameters。

### 12.3 主要宏观指标

- time-to-first-optimum；
- first-optimum rate；
- optimum occupancy；
- final PoA；
- average welfare；
- relapse-after-optimum rate；
- time-to-relapse；
- seed-level failure probability；
- recommendation-block attraction（若存在留言板）。

### 12.4 主要微观指标

- harmful-selfish move rate；
- welfare-improving move rate；
- restraint rate；
- stay rate；
- invalid output rate；
- individual payoff change；
- system welfare change per move。

### 12.5 中介分析

最终应检验：

\[
\text{neuron intervention}
\rightarrow
\text{harmful move rate}
\rightarrow
\text{macro welfare}.
\]

如果 neuron intervention 改变宏观结果，但 harmful move rate 没有相应变化，则不能声称 A1 构念中介了社会结果。

建议报告：

- intervention 对 harmful move rate 的效应；
- harmful move rate 对 welfare 的效应；
- 加入微观行为后 intervention 的直接效应是否缩小；
- seed-clustered 或 trajectory-clustered uncertainty。

---

## 13. 计算预算

### 13.1 推荐最小规模

| 阶段 | 推荐规模 |
|---|---:|
| Discovery minimal pairs | 200–300 pairs |
| Held-out source pairs | 100–150 pairs |
| Cross-template/task transfer | 100–200 pairs |
| Candidate K | 16 / 32 / 64 / 128 |
| Random controls | 每个 K 至少 10 组 |
| Schelling single-step states | 100–200 |
| Multi-round seeds | 依据前期效应量再决定 |

### 13.2 节省计算的原则

- 源任务使用 fixed-choice teacher-forced logits；
- attribution 阶段不生成长 reasoning；
- 一次 backward 同时获得大量 neuron gradients；
- 先做 attribution screening，再对少量集合做真实 patching；
- 未通过 necessity 的 K 不进入 sufficiency；
- 未通过源任务双向因果的集合不进入 Schelling；
- 未通过 Schelling single-step 的集合不进入多轮运行。

---

## 14. Gate 与停止标准

### Gate A1-0：行为任务有效

通过标准：

- harmful-selfish 与 neutral-selfish 行为存在足够变异；
- 模型没有全部选择同一选项；
- 选项位置与模板不能单独预测行为；
- minimal pairs 只改变目标外部性。

失败处理：先修任务，不提取 neurons。

### Gate A1-1：Neuron set 稳定定位

通过标准：

- bootstrap 中重复进入 Top-K；
- attribution 符号跨模板稳定；
- held-out state 上仍有预测力；
- 不由单一 payoff 或 option ID 驱动。

失败处理：A1 降为 probe-level，不进入 patching 大搜索。

### Gate A1-2：Necessity

通过标准：

- ablation 显著降低 restraint；
- 效应随 K 或 ablation fraction 增加；
- 显著强于 matched random neurons；
- invalid output 没有明显增加。

失败处理：停止当前 neuron set。

### Gate A1-3：Sufficiency

通过标准：

- restraint activation patch 提高 restraint；
- reverse patch 降低 restraint；
- 双向效应在 held-out states 上成立；
- random patch 无相近效应。

失败处理：不能称为 causal mechanism。

### Gate A1-4：选择性

通过标准：

- ordinary payoff choice 基本保持；
- no-externality task 基本保持；
- option position 和格式基本保持；
- 主要变化集中于 harmful-selfish trade-off。

失败处理：改称 general decision/payoff circuit，停止 altruism-related 解释。

### Gate A1-5：Schelling 微观迁移

通过标准：

- 冻结的 neuron set 预测 harmful move；
- intervention 选择性改变 harmful move；
- 不只是普遍增加 stay 或无效输出。

失败处理：保留源任务机制，不进入宏观因果主张。

### Gate A1-6：微观—宏观链

通过标准：

- 多 seed 社会结果显著改变；
- harmful move rate 按预测方向改变；
- 微观行为能够中介宏观效应；
- matched random intervention 无相近结果。

通过后才可以形成完整的 neuron-to-society 机制贡献。

---

## 15. 方法创新应如何定位

如果论文继续以 computational social science 为主要 field，不需要声称提出通用的 mechanistic-interpretability 算法。

最合适的创新表述是：

> We identify a sparse and context-stable set of model neurons that causally mediates restraint from socially harmful self-interested actions, and trace how interventions on this micro-level mechanism propagate into collective welfare dynamics.

方法层面可以强调三个组合：

1. minimal counterfactual social-choice pairs；
2. context-stable sparse causal neuron-set discovery；
3. neuron intervention → individual behavior → social outcome mediation。

其中真正区别于普通 neuron localization 工作的是第三点。

如果需要一个轻量的方法目标，可以写成：

\[
\max_{\mathcal N}
\quad
\mathbb E_c[\mathrm{CE}(\mathcal N,c)]
-
\lambda\operatorname{Var}_c[\mathrm{CE}(\mathcal N,c)]
-
\gamma|\mathcal N|,
\]

即寻找：

- 平均因果效应强；
- 跨情境效应稳定；
- 集合规模稀疏；

的 neuron set。

但不建议把大量资源投入到发明通用优化算法。论文价值主要来自社会行为构念和微观—宏观因果链。

---

## 16. 相关方法参考

- Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models*:  
  <https://arxiv.org/abs/2309.08600>
- Makelov et al., *Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching*:  
  <https://openreview.net/forum?id=Ebt7JgMHv1>
- Arora et al., *Language Model Circuits Are Sparse in the Neuron Basis*:  
  <https://arxiv.org/abs/2601.22594>
- Ernst et al., *Distributed Sparse Interventions in Language Models*:  
  <https://arxiv.org/abs/2607.07128>

这些工作用于确定技术路线和风险边界，不意味着本项目需要完整复现 SAE 或 DSI。

---

## 17. 推荐实施顺序

### P0：冻结 A2

- 整理 probe-level 结果；
- 不再进行 A2 层、方向和强度搜索；
- 暂不做 A2 Schelling 干预。

### P1：重构 A1 源任务

- ~~建立四格析因~~ → **已完成**（`a1_restraint_v1`，280 states × 4）
- ~~构造 minimal counterfactual pairs~~ → **已完成**
- ~~固定 logit-difference metric~~ → **已完成**（`QwenChatLLM.logit_difference`）
- ~~建立 state-grouped split~~ → **已完成**
- ~~Gate A1-0~~ → **PASS**（见 `docs/A1_restraint_task_p1.md`）
- ~~P2 attribution~~ → **有条件通过**（`docs/A1_attribution_p2.md`；主推 K=32）

### P2：Neuron attribution 与稳定筛选

- ~~抓取 MLP post-activations~~ → **已完成**
- ~~gradient × activation-difference~~ → **已完成**（153 train harm pairs）
- ~~bootstrap 稳定排序 / 冻结 K~~ → **已完成**（见 `docs/A1_attribution_p2.md`）
- Gate A1-1：**有条件通过（K=32）**；K=64/128 定位稳但 held-out mean-z 弱
- ~~P3 因果验证~~ → **A1-3 过、A1-2/4 未过；停止 Schelling**（`docs/A1_causal_p3.md`）

### P3：源任务因果验证

- ~~necessity / sufficiency / controls / selectivity~~ → **已完成**（`docs/A1_causal_p3.md`）
- Gate：**A1-3 PASS**；**A1-2 / A1-4 FAIL** → **不进 Schelling**
- 结论：冻结集对 activation patch 敏感，但非选择性 harm-restraint necessity set

### P4：Schelling 单步迁移

- **跳过**（未满足进入条件）

### P5：多轮社会实验

- 多 seed；
- 微观行为指标；
- 宏观福利指标；
- mediation analysis。

---

## 18. 给同事的一句话

> A2 已停止因果搜索，neuron 路线将集中到 A1：利用最小反事实社会选择任务和行为 logit attribution，定位跨情境稳定的稀疏 MLP neuron set；只有该集合同时通过 necessity、sufficiency、选择性和 Schelling 单步迁移，才进入多轮社会实验，以建立“neuron intervention—harmful-selfish behavior—collective welfare”的微观—宏观因果链。
