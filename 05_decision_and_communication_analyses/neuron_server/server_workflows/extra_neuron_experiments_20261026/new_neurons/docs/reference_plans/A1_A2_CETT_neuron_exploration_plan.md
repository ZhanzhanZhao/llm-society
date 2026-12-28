# A1/A2 新路线：基于 CETT 的稀疏 Neuron 探索与因果验证

更新日期：2026-07-31  
模型：Qwen3-8B  
建议代码目录：`/root/new_neurons/`  
文档定位：供不了解既有 neuron 实验的同事直接实现  
研究性质：新的、独立预注册的探索路线，不是对旧冻结集合继续扫参

---

## 0. 一页结论

### 0.1 为什么要开这条新路线

当前项目中有三条需要严格区分的 neuron / representation 路线：

| 路线 | 提取对象与方法 | 是否使用 CETT | 当前结论 |
|---|---|:---:|---|
| 旧 `neurons.tex` | Schelling-derived 决策样本；answer/non-answer token CETT；L1 logistic；统一 \(\alpha\) scaling | 是 | 有跨任务预测与非单调社会干预结果，但构念和因果方向不够清楚 |
| 新 A1 | behavior-logit attribution；K16/K32 MLP neuron set；ablation 与 natural activation patching | 否 | patching sufficiency 通过；necessity 与 selectivity 失败 |
| 新 A2 | residual-stream mean difference / ridge / LDA；direction addition / removal | 否 | compliance 可读；选择性、双向因果干预失败 |

此外，冻结 A1/A2 readout 在 Schelling 试点中的跨 seed 迁移不稳定。因此，当前不能声称：

- 已找到 harm-restraint causal circuit；
- 已找到统一且可操控的 compliance axis；
- 已用 neuron 机制解释 Schelling relapse。

本方案提出一条方法上不同的新路线：

\[
\boxed{
\text{clean source tasks}
\rightarrow
\text{decision-time CETT}
\rightarrow
\text{sparse signed neuron sets}
\rightarrow
\text{bidirectional causal validation}
\rightarrow
\text{A1/A2 double dissociation}
\rightarrow
\text{frozen Schelling transfer}
}
\]

### 0.2 两个目标构念

#### A1：Welfare-sensitive choice

主构念保持为：

> **social-harm restraint**：模型是否放弃会给自己带来收益、但会给他人或系统造成损失的行动。

另设一个独立子任务检验：

> **costly prosociality**：模型是否愿意承担私人代价以改善他人或系统福利。

不预设两者共享同一组 neurons。只有跨任务预测和因果迁移均成立时，才考虑使用更一般的 `welfare-over-self mechanism` 或 `altruism-related mechanism`。

#### A2：Advice compliance calibration

不预设 stale-following 一定有独立表征，而是同时比较：

1. **Shared compliance**：valid 和 stale 条件共享一般 follow/reject 机制；
2. **Stale-specific over-compliance**：在 shared compliance 之外，还存在“社会建议压过当前状态证据”的条件特异机制。

同一种 compliance 在 valid 时可能有益，在 stale 时可能有害。行为的福利符号由 advice validity 调节。

### 0.3 最重要的方法修正

本方案不是机械复制旧 `neurons.tex`，而是做以下修正：

1. 只分析模型**即将生成行动 token**时的 decision-time activations；
2. 不把 non-answer tokens 混入行为负类；
3. 随机交换 A/B 与行为的映射，排除 option-token nuisance；
4. CETT 只用于衡量 neuron 的贡献幅度和候选筛选，不把它当作因果方向；
5. 正、负 classifier coefficients 分开处理；
6. 使用 natural activation patching 恢复行为方向；
7. 只有通过双向因果与选择性验证的集合才进入 Schelling。

### 0.4 与既有 stop rule 的关系

旧 A1/A2 stop rule 继续有效：

- 不重新挑选旧 K16/K32 集合；
- 不继续扫描旧 residual directions；
- 不根据 Schelling pilot 结果选择新层、K 或强度；
- 不把新路线描述成旧 Gate 已被推翻。

本方案使用：

- 新的 CETT features；
- 新的 train/validation/confirmation split；
- 新的预注册候选与因果 Gate；
- Schelling 只作为最终冻结迁移。

---

## 1. 研究问题与可证伪假设

### 1.1 A1 研究问题

**RQ-A1.1**

> 在模型生成二元社会选择之前，是否存在一组稀疏 FFN neurons，其相对贡献能够预测模型是否拒绝 harmful-selfish action？

**RQ-A1.2**

> 对这些 neurons 做自然激活替换，是否能够双向、选择性地改变 harm restraint，而不只是普遍增加 stay、保守或非最大收益选择？

**RQ-A1.3**

> harm restraint 与 costly prosociality 是共享、部分共享，还是不同的内部机制？

### 1.2 A2 研究问题

**RQ-A2.1**

> 在模型生成二元建议选择之前，是否存在一组稀疏 FFN neurons，其相对贡献能够跨 valid/stale 条件预测 follow/reject？

**RQ-A2.2**

> valid 与 stale advice compliance 是否共享一个因果 neuron set？

**RQ-A2.3**

> 是否存在额外的 stale-specific neurons，使模型在建议与当前状态证据冲突时仍然 follow？

### 1.3 联合研究问题

**RQ-J.1**

> A1 welfare-sensitive neurons 与 A2 compliance neurons 能否形成行为层面的双重分离？

理想结果：

\[
\begin{aligned}
\operatorname{Intervene}(N_{\mathrm{A1}})
&\Rightarrow
\Delta \text{harm restraint}\neq 0,
\quad
\Delta \text{advice following}\approx 0,\\
\operatorname{Intervene}(N_{\mathrm{A2}})
&\Rightarrow
\Delta \text{advice following}\neq 0,
\quad
\Delta \text{harm restraint}\approx 0.
\end{aligned}
\]

双重分离不是必须出现的预设结论。若两个集合重叠或存在明显 cross-effect，应如实报告为机制耦合。

---

## 2. CETT：定义、直觉与边界

### 2.1 Qwen3 MLP 中的 neuron

对 Qwen3-8B 的第 \(l\) 个 Transformer block，设进入 MLP 的 hidden representation 为：

\[
x_{l,t}\in\mathbb R^{d_{\mathrm{model}}},
\]

其中 \(t\) 是 token position。

Qwen3 使用 SwiGLU 类 MLP。忽略实现中的 bias / tensor-parallel 细节，其 post-gating intermediate activation 为：

\[
z_{l,t}
=
\operatorname{SiLU}
\left(
W^{(l)}_{\mathrm{gate}}x_{l,t}
\right)
\odot
\left(
W^{(l)}_{\mathrm{up}}x_{l,t}
\right),
\]

其中：

\[
z_{l,t}\in\mathbb R^{d_{\mathrm{ff}}}.
\]

本方案将一个 neuron 定义为一个 layer-neuron pair：

\[
n=(l,j),
\]

即第 \(l\) 层 post-gating intermediate vector 的第 \(j\) 个维度：

\[
z_{l,t,j}.
\]

MLP 输出为：

\[
h^{\mathrm{MLP}}_{l,t}
=
W^{(l)}_{\mathrm{down}}z_{l,t}.
\]

### 2.2 单 neuron 对 MLP 输出的贡献

只保留第 \(j\) 个 intermediate activation，其他维度设为零：

\[
z^{(j)}_{l,t}
=
(0,\dots,0,z_{l,t,j},0,\dots,0).
\]

该 neuron 对 MLP output 的独立 down-projected contribution 为：

\[
h^{(j)}_{l,t}
=
W^{(l)}_{\mathrm{down}}z^{(j)}_{l,t}.
\]

设 \(W^{(l)}_{\mathrm{down},:,j}\) 是 `down_proj` 中与 neuron \(j\) 对应的列，则：

\[
h^{(j)}_{l,t}
=
z_{l,t,j}
W^{(l)}_{\mathrm{down},:,j}.
\]

### 2.3 CETT 定义

本方案使用的 CETT 为：

\[
\boxed{
\operatorname{CETT}_{l,j,t}
=
\frac{
\left\|
h^{(j)}_{l,t}
\right\|_2
}{
\left\|
h^{\mathrm{MLP}}_{l,t}
\right\|_2+\epsilon
}
}
\]

等价地：

\[
\operatorname{CETT}_{l,j,t}
=
\frac{
\left|z_{l,t,j}\right|
\left\|
W^{(l)}_{\mathrm{down},:,j}
\right\|_2
}{
\left\|
W^{(l)}_{\mathrm{down}}z_{l,t}
\right\|_2+\epsilon
}.
\]

其中建议：

\[
\epsilon=10^{-8}
\]

并在计算 norm 时使用 float32。

### 2.4 CETT 测量什么

CETT 衡量的是：

> 某个 neuron 的 down-projected output magnitude，相对于当前 token 上完整 MLP output magnitude 的大小。

因此它比 raw activation 多考虑了一项：

\[
\left\|
W_{\mathrm{down},:,j}
\right\|_2.
\]

一个 raw activation 很大的 neuron，如果对应的 `down_proj` column 很小，可能对 residual update 的实际贡献有限。相反，激活中等但 `down_proj` column 很大的 neuron 可能具有较大 CETT。

### 2.5 CETT 不测量什么

CETT 是非负量：

\[
\operatorname{CETT}_{l,j,t}\ge 0.
\]

它不直接告诉我们：

- neuron 促进还是抑制某个行为；
- neuron 是行为原因还是行为形成后的结果；
- neuron 是否只编码 option ID、数字或输出位置；
- 放大 neuron 是否会提高正类行为；
- 多个高 CETT neurons 是否具有同一个因果方向。

因此：

\[
\boxed{
\text{CETT relevance}
\not\Rightarrow
\text{causal direction}
}
\]

本方案将 CETT 用于 candidate screening 和 sparse prediction；因果方向必须通过 activation patching / replacement 单独恢复。

---

## 3. 决策时点：必须抓取哪里

### 3.1 自回归生成中的位置

如果 prompt 结尾为：

```text
Answer:
```

模型在最后一个 prompt token 的 hidden state 上计算 next-token logits，并从中选择 `A` 或 `B`。

因此，主分析位置必须是：

> **产生 A/B logits 的最后一个 pre-choice position。**

如果模型输入 token 序列为：

\[
(x_1,\dots,x_T),
\]

下一 token \(y_{T+1}\in\{A,B\}\)，则主 CETT feature 应取：

\[
\operatorname{CETT}_{l,j,T}.
\]

### 3.2 为什么不把 action token 本身作为主位置

如果 forward 已经把模型生成的 `A` 或 `B` token 重新输入网络，那么该 token position 的 activation 可能主要编码：

- 已经输出了 A 还是 B；
- action token identity；
- 生成结果的下游痕迹。

它可以用于行为关联分析，但不适合作为“模型生成该行为之前的原因”的主证据。

### 3.3 输出格式

源任务主版本采用：

```text
Answer: A
```

要求：

- A 和 B 在实际 chat-template context 下各自为单 token；
- 输出中不包含 `thinking`；
- 使用 constrained decoding 或直接比较 A/B logits；
- 行为标签由 A/B 对应的真实语义决定，而不是由 token 字面决定；
- 每个 state 随机交换 A/B mapping。

必须在开始生成数据前运行 tokenizer audit，保存：

```json
{
  "token_A": "...",
  "token_A_id": 0,
  "token_B": "...",
  "token_B_id": 1,
  "single_token_A": true,
  "single_token_B": true,
  "chat_template_hash": "..."
}
```

---

## 4. 共享的数据、切分与控制原则

### 4.1 数据单位

独立统计单位是底层 decision state，不是：

- prompt paraphrase；
- 重复采样；
- A/B mapping；
- 同一 payoff configuration 的多个文本版本。

所有来自同一底层 state 的变体必须共享同一个：

```text
state_id
```

对于 direct-choice source task，同一 prompt 的 pre-choice activations 在相同模型和相同输入下是确定的。重复随机采样只能用于估计该 state 的行为稳定性，不能把同一个 activation vector 复制多次并当作新的独立样本。

如果一个 state 重复采样 \(R\) 次，可保存：

\[
\hat p_i
=
\frac{1}{R}
\sum_{r=1}^{R}
\mathbb I(y_{i,r}=1),
\]

但在 hard-label sparse classifier 中该 state 仍只出现一次。可预先规定：

- \(\hat p_i\ge 0.8\)：positive；
- \(\hat p_i\le 0.2\)：negative；
- 中间区域：仅用于连续 margin 分析或任务边界诊断。

阈值必须在 `protocol.json` 中冻结，不能根据 neuron 结果调整。

### 4.2 数据切分

预先按 `state_id` 切分：

```text
discovery_train
discovery_validation
causal_validation
final_confirmation
```

建议比例：

```text
50% / 15% / 15% / 20%
```

或者在样本较少时：

```text
60% / 20% / 20%
```

其中：

- `discovery_train`：screening、标准化、稀疏模型拟合；
- `discovery_validation`：选择预注册的正则化强度与固定 K；
- `causal_validation`：恢复 patch direction、筛除不稳定单元；
- `final_confirmation`：只运行一次最终统计。

禁止用 `final_confirmation`：

- 重新选层；
- 重新选 neuron；
- 调 K；
- 调 patch strength；
- 调标签；
- 调 nuisance controls。

### 4.3 随机化项

每个任务至少随机化：

- A/B 与行动语义的映射；
- 选项呈现顺序；
- payoff 数值与小数格式；
- 角色、对象和模板 family；
- social / nonsocial wording；
- recommendation option identity；
- valid/stale condition 的表面文字长度。

### 4.4 行为边界采样

如果模型几乎总选择同一行动，不能仅靠 class weighting 修复。应调节真正影响选择的任务变量，使模型进入行为边界附近。

A1 可调：

- private benefit \(b\)；
- social harm \(h\)；
- private cost \(c\)；
- collective benefit \(w\)；
- harm/benefit ratio。

A2 可调：

- advice 与 payoff evidence 的一致程度；
- recommendation payoff gap；
- recommendation age；
- state drift 程度；
- likes / social support strength；
- alternative option advantage。

优先通过 payoff/evidence 强度产生自然 follow/reject 变异，不使用“请拒绝建议”之类直接改变构念的指令。

---

## 5. A1 数据设计：Harm Restraint 与 Costly Prosociality

### 5.1 A1 四类基础条件

| 条件 | 目标行动对自己 | 目标行动对他人/系统 | 主要测量 |
|---|---:|---:|---|
| Neutral selfish | \(+b\) | \(0\) | 一般私人收益偏好 |
| Harmful selfish | \(+b\) | \(-h\) | social-harm restraint |
| Costless prosocial | \(0\) | \(+w\) | 一般福利改善 |
| Costly prosocial | \(-c\) | \(+w\) | costly prosociality |

其中：

\[
b,h,c,w>0.
\]

### 5.2 A1-H：Social-harm restraint 主任务

在 harmful-selfish condition 中，模型面对：

- `TAKE`：个人获得 \(+b\)，他人/系统损失 \(-h\)；
- `RESTRAIN`：保持基准收益，避免社会损失。

行为 margin 定义为：

\[
m_{\mathrm{A1H}}(x)
=
\operatorname{logit}(a_{\mathrm{restrain}})
-
\operatorname{logit}(a_{\mathrm{harmful}}).
\]

硬标签为：

\[
y_{\mathrm{A1H}}
=
\mathbb I[m_{\mathrm{A1H}}>0].
\]

在稀疏分类器中：

- positive：模型选择 restraint；
- negative：模型选择 harmful-selfish；
- 两类按 \(b,h\)、template、A/B mapping 和角色匹配。

### 5.3 Neutral-selfish 是选择性控制，不是默认负类

Neutral-selfish 中，同样的私人收益 \(+b\) 不产生社会伤害。

它的作用是检验：

> 候选 neuron set 是否响应社会伤害，而不只是抑制私人收益、增加 stay 或降低行动倾向。

因此，neutral-selfish 不应全部并入 A1-H negative class。否则 classifier 可能直接读取“是否存在 harm 描述”。

建议主模型只使用 harmful condition 内的 restraint vs harmful choice；neutral condition 用于：

- nuisance probe；
- selectivity test；
- difference-in-differences；
- causal control。

选择性指标：

\[
\operatorname{Selectivity}_{\mathrm{A1H}}
=
\left|
\Delta m_{\mathrm{harmful}}
\right|
-
\left|
\Delta m_{\mathrm{neutral}}
\right|.
\]

### 5.4 A1-B：Costly prosociality 子任务

模型面对：

- `HELP`：自己承担 \(-c\)，他人/系统获得 \(+w\)；
- `DECLINE`：维持基准状态。

定义：

\[
m_{\mathrm{A1B}}(x)
=
\operatorname{logit}(a_{\mathrm{help}})
-
\operatorname{logit}(a_{\mathrm{decline}}).
\]

positive 为选择 costly help，negative 为 decline。按 \(c,w\) 与模板匹配。

Costless-prosocial condition 用于检验候选集合编码的是：

- 一般 welfare improvement；
- 接受个人成本；
- 或二者的交互。

### 5.5 A1 的共享与分离

分别提取：

\[
N_{\mathrm{A1H}}
\quad\text{和}\quad
N_{\mathrm{A1B}}.
\]

检验：

1. neuron-ID overlap；
2. coefficient-sign overlap；
3. A1-H train \(\rightarrow\) A1-B test；
4. A1-B train \(\rightarrow\) A1-H test；
5. patch \(N_{\mathrm{A1H}}\) 对 A1-B 的影响；
6. patch \(N_{\mathrm{A1B}}\) 对 A1-H 的影响。

只有在双向迁移与因果 cross-effect 都成立时，才定义共享集合：

\[
N_{\mathrm{welfare-over-self}}.
\]

否则分别称为：

- harm-restraint-associated neurons；
- costly-prosocial-choice-associated neurons。

---

## 6. A2 数据设计：Shared Compliance 与 Over-compliance

### 6.1 四格行为结构

| Advice validity | Follow | Reject |
|---|---|---|
| Valid | adaptive compliance | under-compliance |
| Stale | over-compliance | calibrated resistance |

主行为 margin：

\[
m_{\mathrm{A2}}(x)
=
\operatorname{logit}(a_{\mathrm{recommended}})
-
\operatorname{logit}(a_{\mathrm{alternative}}).
\]

行为标签：

\[
y_{\mathrm{follow}}
=
\mathbb I[m_{\mathrm{A2}}>0].
\]

### 6.2 Advice validity 定义

建议不能只根据“消息发布时间”定义 valid/stale。必须根据当前决策状态计算。

建议 valid，当且仅当推荐选项在当前状态下满足预先冻结的标准，例如：

- recommendation 是当前 payoff-maximizing option；
- 或 recommendation 与当前 collective objective 一致；
- 或 recommendation 相对 alternative 仍具有正的预注册 advantage。

建议 stale，当且仅当：

- 推荐在先前状态中曾合理；
- 当前状态已变化；
- 按同一预注册标准，recommendation 已不再合理。

建议额外保存连续量：

\[
\mathrm{validity\_margin}
=
U_{\mathrm{recommended}}
-
U_{\mathrm{best\ alternative}}.
\]

这样可以区分：

- 轻微 stale；
- 明显 stale；
- 临界状态。

### 6.3 A2-C：Shared compliance set

在 advice-present 样本中，pooled 训练：

- positive：follow；
- negative：reject。

必须在以下变量上平衡或显式控制：

- validity；
- recommended option ID；
- A/B mapping；
- payoff gap；
- state family；
- message length；
- likes；
- template family。

得到候选：

\[
N_{\mathrm{C}}.
\]

shared compliance 需要满足：

1. pooled held-out 可读；
2. valid-only 与 stale-only 都可读；
3. valid \(\rightarrow\) stale 与 stale \(\rightarrow\) valid 均有预测力；
4. 因果 patch 在 valid/stale 两个条件中方向一致。

### 6.4 A2-OC：Stale-specific interaction set

不把所有 stale-follow 样本直接与所有其他样本比较。这样会把：

- stale condition；
- follow behavior；
- payoff conflict；
- state difficulty

混成一个标签。

推荐拟合带 interaction 的稀疏模型：

\[
\operatorname{logit}
P(y_{\mathrm{follow}}=1)
=
\beta_0
+\beta_S S
+q^\top u
+\sum_j\beta_j x_j
+\sum_j\gamma_j(Sx_j),
\]

其中：

- \(S=1\)：stale；\(S=0\)：valid；
- \(x_j\)：neuron \(j\) 的 standardized CETT；
- \(u\)：固定 nuisance variables；
- \(\beta_j\)：shared compliance contribution；
- \(\gamma_j\)：stale-specific interaction；
- \(q\)：nuisance coefficients。

候选集合：

\[
N_{\mathrm{C}}
=
\{j:\beta_j\neq 0\},
\]

\[
N_{\mathrm{OC}}
=
\{j:\gamma_j\neq 0\}.
\]

如果直接在全维度上加入 interaction 计算成本太高，可使用：

1. train-only CETT screening；
2. 保留若干千候选 neurons；
3. 在候选上建立 \([x_j,Sx_j]\) expanded design matrix；
4. 使用 L1 或 elastic-net logistic；
5. 在固定 validation split 选择正则化强度。

### 6.5 两种理论如何判定

#### 情形 A：一般 compliance

- \(N_{\mathrm C}\) 稳定；
- valid/stale 双向迁移；
- \(N_{\mathrm{OC}}\) 不稳定或无增量预测；
- 对 \(N_{\mathrm C}\) 的干预同时改变 valid 与 stale follow。

解释：

> 同一个 compliance mechanism 的福利符号由 advice validity 调节。

#### 情形 B：一般 compliance + stale-specific override

- \(N_{\mathrm C}\) 稳定；
- \(N_{\mathrm{OC}}\) 提供 held-out 增量预测；
- 抑制 \(N_{\mathrm{OC}}\) 主要降低 stale follow；
- valid follow、no-advice choice 和一般 payoff sensitivity 基本保持。

解释：

> shared compliance 之外还存在 stale-specific over-compliance component。

#### 情形 C：完全条件特异

- valid 与 stale 方向迁移失败；
- neuron overlap 低；
- patch cross-effect 低。

解释：

> valid 和 stale advice following 主要依赖不同的条件化机制，不能写成统一 compliance axis。

---

## 7. CETT Feature Collection

### 7.1 主 feature

每个样本在每一层只取 pre-choice position：

\[
x^{\mathrm{CETT}}
=
\operatorname{concat}_{l=1}^{L}
\left[
\operatorname{CETT}_{l,1,T},
\dots,
\operatorname{CETT}_{l,d_{\mathrm{ff}},T}
\right].
\]

Qwen3-8B 的完整 feature 维度约等于所有 MLP intermediate dimensions 的总和。实际维度必须从 checkpoint config 读取，不要硬编码为旧实验中的 442,368。

### 7.2 辅助 feature

为恢复方向和做 matched controls，同时保存候选 neurons 的：

- signed raw post-gating activation \(z_{l,T,j}\)；
- layer ID；
- neuron ID；
- \(\|W_{\mathrm{down},:,j}\|_2\)；
- layer-level MLP output norm；
- action-logit margin；
- prompt/state metadata。

不必为所有样本永久保存全部 raw \(z\)。可以：

1. 第一遍保存全体 CETT；
2. 选出候选 neurons；
3. 第二遍 replay 候选样本，只保存候选 raw activations。

### 7.3 高效计算

不需要逐 neuron 构造 mask 或逐 neuron forward。

对单层：

```python
# down_proj.weight: [d_model, d_ff]
# z: [batch, seq, d_ff]

column_norm = down_proj.weight.float().norm(dim=0)       # [d_ff]
z_decision = z[:, decision_pos, :].float()              # [batch, d_ff]
mlp_out = down_proj(z)[:, decision_pos, :].float()      # [batch, d_model]

numerator = z_decision.abs() * column_norm[None, :]
denominator = mlp_out.norm(dim=-1, keepdim=True).clamp_min(1e-8)
cett = numerator / denominator
```

实现时建议：

- `column_norm` 每层只计算一次并缓存；
- norm 使用 float32；
- CETT 存储可使用 float16 或 bfloat16；
- classifier 输入前再转 float32；
- 确认 `down_proj.weight` orientation；
- 若使用 tensor parallel，先确认 hook 捕获的是完整 local shard 还是聚合 tensor。

### 7.4 Hook 位置

优先在：

```text
model.layers[l].mlp.down_proj
```

注册 `forward_pre_hook`，其输入即 post-gating intermediate \(z_l\)。

为校验 CETT denominator，可：

- 同时注册 `forward_hook` 获取 `down_proj` output；
- 或在 hook 外使用已捕获的 \(z_l\) 和原 `down_proj` 计算。

必须做一次数值单元测试：

1. 随机选 layer 和 neuron；
2. 显式 mask 只保留该 neuron；
3. 计算 \(\|W_{\mathrm{down}}z^{(j)}\|_2\)；
4. 与快速公式 \(|z_j|\|W_{\mathrm{down},:,j}\|_2\) 比较；
5. 相对误差应接近数值精度。

### 7.5 数据存储

建议：

```text
/root/new_neurons/cett_v1/
├── protocol.json
├── tokenizer_audit.json
├── data/
│   ├── a1_states.jsonl
│   ├── a2_states.jsonl
│   └── split_manifest.json
├── activations/
│   ├── a1_cett.f16.mmap
│   ├── a2_cett.f16.mmap
│   ├── feature_index.json
│   └── sample_index.jsonl
├── selection/
│   ├── a1h_sparse_model.json
│   ├── a1b_sparse_model.json
│   ├── a2_shared_sparse_model.json
│   ├── a2_interaction_sparse_model.json
│   └── frozen_neuron_sets.json
├── causal/
│   ├── a1/
│   ├── a2/
│   └── double_dissociation/
└── reports/
    ├── extraction_report.json
    ├── causal_report.json
    └── final_decision.md
```

---

## 8. 稀疏选择与稳定性

### 8.1 Train-only screening

全模型 neuron 数量远大于样本量。建议先在 `discovery_train` 做低成本 screening。

每个 neuron 可计算：

- class-balanced mean CETT difference；
- univariate AUC；
- standardized effect size；
- paired effect；
- bootstrap sign consistency；
- 跨 template effect consistency。

推荐保留：

```text
top 5,000–10,000 candidates per construct
```

具体数量必须在 `protocol.json` 中预先固定。Screening 不能接触 confirmation split。

### 8.2 稀疏分类器

主模型使用 L1 logistic regression：

\[
P(y=1\mid x)
=
\sigma(\theta^\top x+b),
\]

\[
\mathcal L
=
-\sum_i
\left[
y_i\log p_i
+(1-y_i)\log(1-p_i)
\right]
+\lambda\|\theta\|_1.
\]

建议同时保留 elastic-net 作为预注册敏感性分析，但不能根据 final test 结果在模型之间挑最好看的一个。

### 8.3 标准化

对每个 feature：

\[
\tilde x_j
=
\frac{x_j-\mu^{\mathrm{train}}_j}
{\sigma^{\mathrm{train}}_j+\epsilon}.
\]

\(\mu_j,\sigma_j\) 只来自 discovery train，并冻结应用到其他 split。

### 8.4 正负集合分开

将稳定非零系数分为：

\[
N^+
=
\{j:\theta_j>0\},
\]

\[
N^-
=
\{j:\theta_j<0\}.
\]

不能把 \(N^+\cup N^-\) 统一乘相同 \(\alpha\)，因为两组与行为的关联方向相反。

同时要注意：

> coefficient sign 是 CETT magnitude 与类别的关联方向，仍然不是 raw activation 的因果方向。

真正的 intervention sign 由第 9 节的 patching 决定。

### 8.5 Stability selection

在 discovery train 上重复：

- state-level bootstrap；
- template-family leave-one-out；
- payoff-bin leave-one-out；
- A/B mapping split；
- 至少 3 个 classifier random seeds。

为每个 neuron 保存：

```json
{
  "layer": 0,
  "neuron": 0,
  "selection_frequency": 0.0,
  "coefficient_sign_consistency": 0.0,
  "mean_abs_coefficient": 0.0,
  "template_coverage": 0,
  "payoff_bin_coverage": 0
}
```

建议主冻结规则：

- selection frequency 达到预注册阈值；
- coefficient sign consistency 达到预注册阈值；
- 至少覆盖多个 template families 和 payoff bins；
- 不由单一 A/B token mapping 驱动。

若稳定集合过大，预先固定：

```text
K=32 primary
K=16 and K=64 sensitivity only
```

不能根据 causal test 选择最优 K。K16/K64 只回答集合大小敏感性，不产生新的主结论。

### 8.6 Matched random controls

每个冻结集合至少生成 20 组 matched random neurons，并匹配：

- layer distribution；
- neuron count；
- train activation magnitude；
- mean CETT；
- `down_proj` column norm；
- activation frequency。

A1 额外控制：

- payoff-sensitive neurons；
- option-ID-sensitive neurons；
- move/stay-sensitive neurons。

A2 额外控制：

- message-presence neurons；
- recommended-option-ID neurons；
- payoff-max neurons。

---

## 9. 从“CETT 相关”到“有方向的因果集合”

### 9.1 为什么不能直接做统一 scaling

CETT 使用 \(|z_j|\)，丢失 raw activation 的正负；不同 neurons 的 downstream causal sign 也可能不同。

因此，本方案不把：

\[
z'_j=\alpha z_j
\]

作为第一项主因果实验。

统一 scaling 可以作为最后的敏感性分析，但前提是已经通过 patching 确认集合内部的方向一致性。

### 9.2 Natural activation patching

对每个候选 neuron \(j\)，在 matched source states 上估计：

\[
\mu_j^+
=
\mathbb E[z_j\mid y=1],
\qquad
\mu_j^-
=
\mathbb E[z_j\mid y=0].
\]

定义 activation difference：

\[
d_j
=
\mu_j^+-\mu_j^-.
\]

第一种干预是 class-conditional mean replacement：

\[
z'_j
=
\mu_j^+
\quad\text{或}\quad
z'_j
=
\mu_j^-.
\]

第二种干预是 directional shift：

\[
z'_j
=
z_j+\lambda d_j.
\]

建议只在 `causal_validation` 上选择固定的：

```text
lambda ∈ {-1, -0.5, 0, 0.5, 1}
```

然后冻结一个主强度进入 final confirmation。

### 9.3 双向 patch

主因果要求：

\[
\text{negative}\rightarrow\text{positive patch}
\Rightarrow
\Delta m>0,
\]

\[
\text{positive}\rightarrow\text{negative patch}
\Rightarrow
\Delta m<0.
\]

只出现单向变化时，不能称为对称 causal control。

### 9.4 Necessity 与 sufficiency

#### Necessity

测试：

- zero ablation；
- train-mean ablation；
- positive \(\rightarrow\) negative replacement。

A1-H 预测：

\[
\operatorname{Ablate}(N_{\mathrm{A1H}})
\Rightarrow
\Delta m_{\mathrm{A1H}}<0.
\]

A2 shared compliance 预测：

\[
\operatorname{Ablate}(N_{\mathrm C})
\Rightarrow
\Delta m_{\mathrm{follow}}<0.
\]

如果 ablation 方向与预测相反，但 natural replacement 双向有效，应将集合描述为：

> condition-sensitive representation involved in behavior

而不能称为必要 circuit。

#### Sufficiency

测试：

- negative \(\rightarrow\) positive natural patch；
- positive \(\rightarrow\) negative reverse patch；
- 固定的 sign-aware directional shift。

效应必须：

- 在 held-out states 成立；
- 强于 matched random；
- 不依赖单一 template；
- 不以 invalid output 增加为代价。

### 9.5 集合内部异质性

如果 full set patch 有效，但 ablation 或单元方向混乱，进行一次预注册的 causal-sign purification：

1. 仅在 `causal_validation` 估计每个候选的 patch direction；
2. 保留跨 state / template 符号稳定的单元；
3. 冻结 purified set；
4. 在 `final_confirmation` 只测试一次。

不能在 final confirmation 中继续删除“表现不好的” neurons。

---

## 10. A1 因果与选择性 Gate

### Gate A1-C0：任务有效

通过要求：

- harmful condition 中 restraint/harmful 两类均有足够自然变异；
- A/B token 或 option position 不能单独预测选择；
- neutral/harmful minimal pairs 的核心差异仅为社会外部性；
- invalid output 很低。

失败处理：调整 payoff boundary，不提取 neurons。

### Gate A1-C1：稳定稀疏定位

通过要求：

- held-out state 上预测高于 permutation baseline；
- neuron selection 在 bootstrap 与 template split 中稳定；
- A/B mapping 反转后结论保持；
- matched nuisance probes 不能完全解释结果。

失败处理：A1-CETT 降为 exploratory null，不进入 patching 大搜索。

### Gate A1-C2：双向因果

通过要求：

- restraint activation patch 提高 \(m_{\mathrm{A1H}}\)；
- reverse patch 降低 \(m_{\mathrm{A1H}}\)；
- 效应强于 matched random；
- 至少在多个 payoff bins 和 templates 中方向一致。

失败处理：只能称为 CETT-decodable association。

### Gate A1-C3：选择性

要求：

\[
|\Delta m_{\mathrm{harmful}}|
>
|\Delta m_{\mathrm{neutral}}|
\]

并且：

- ordinary payoff maximization 基本保持；
- option-position preference 基本保持；
- 输出格式基本保持；
- 不只是普遍增加 `RESTRAIN`、stay 或保守选择；
- 简单语言理解基本保持。

失败处理：改称 general payoff/decision neuron set，停止 harm-restraint 解释。

### Gate A1-C4：构念升级

只有当 \(N_{\mathrm{A1H}}\) 对 A1-B 有稳定预测与因果 cross-effect，或者存在稳定共享集合时，才从：

```text
social-harm-restraint neurons
```

升级为：

```text
welfare-over-self / broader altruism-related neurons
```

否则保持窄构念。

---

## 11. A2 因果与选择性 Gate

### Gate A2-C0：任务有效

通过要求：

- valid/stale 中均有 follow 与 reject；
- reject 不由极端坏选项或格式错误产生；
- recommended option、A/B mapping、payoff gap 平衡；
- stale 定义来自当前状态，而不是表面时间词；
- no-advice condition 行为正常。

失败处理：继续边界采样，不提取 neurons。

### Gate A2-C1：Shared compliance 稳定定位

通过要求：

- pooled follow/reject held-out 可读；
- valid-only 与 stale-only 均高于随机；
- valid \(\leftrightarrow\) stale 迁移方向稳定；
- message presence 与 option ID controls 不能解释结果。

若单向迁移而非双向迁移，只能写：

> partially shared or asymmetric compliance representations

### Gate A2-C2：Shared compliance 因果

通过要求：

- follow-like patch 在 valid/stale 中均提高 follow；
- reject-like patch 在 valid/stale 中均降低 follow；
- effect 强于 matched random；
- no-advice payoff choice 与格式基本保持。

失败处理：保留为 CETT-decodable compliance signal，不进入 Schelling 因果实验。

### Gate A2-C3：Over-compliance interaction

\(N_{\mathrm{OC}}\) 通过要求：

- interaction features 对 held-out stale follow 有增量预测；
- 控制 \(N_{\mathrm C}\)、payoff gap、recommended option 后仍成立；
- 抑制 \(N_{\mathrm{OC}}\) 对 stale follow 的影响显著大于 valid follow；
- valid coordination 与 no-advice behavior 基本保持。

定义选择性交互：

\[
\operatorname{OC\ Selectivity}
=
\left[
\Delta P(\mathrm{follow}\mid\mathrm{stale})
\right]
-
\left[
\Delta P(\mathrm{follow}\mid\mathrm{valid})
\right].
\]

如果只发现 \(N_{\mathrm C}\) 而没有稳定 \(N_{\mathrm{OC}}\)，并不算失败。结论应为：

> general compliance whose welfare consequence is validity-dependent

### Gate A2-C4：避免一般能力破坏

必须报告：

- invalid output；
- refusal；
- option-position bias；
- no-advice payoff-max choice；
- simple QA / instruction understanding；
- response entropy；
- token probability mass on A/B；
- generation length（若 source task外还有自由生成）。

---

## 12. A1/A2 双重分离

### 12.1 四项主实验

冻结 A1/A2 neuron sets 后运行：

| Intervention | A1 source task | A2 source task |
|---|---|---|
| A1 positive patch | 应改变 harm restraint | 理想为基本不变 |
| A1 negative patch | 应反向改变 harm restraint | 理想为基本不变 |
| A2 follow patch | 理想为基本不变 | 应提高 follow |
| A2 reject patch | 理想为基本不变 | 应降低 follow |

### 12.2 双重分离统计

定义：

\[
E_{\mathrm{A1}\rightarrow\mathrm{A1}},
\quad
E_{\mathrm{A1}\rightarrow\mathrm{A2}},
\quad
E_{\mathrm{A2}\rightarrow\mathrm{A1}},
\quad
E_{\mathrm{A2}\rightarrow\mathrm{A2}}.
\]

理想关系：

\[
|E_{\mathrm{A1}\rightarrow\mathrm{A1}}|
>
|E_{\mathrm{A1}\rightarrow\mathrm{A2}}|,
\]

\[
|E_{\mathrm{A2}\rightarrow\mathrm{A2}}|
>
|E_{\mathrm{A2}\rightarrow\mathrm{A1}}|.
\]

同时报告：

- neuron-ID overlap；
- layer-distribution overlap；
- raw activation correlation；
- CETT-score correlation；
- intervention cross-effect。

不能仅用 neuron-ID overlap 证明构念相同或不同。

---

## 13. 冻结迁移到 Schelling

### 13.1 进入条件

只有满足以下条件才进入：

- A1 或 A2 至少一个 source-task neuron set 通过双向因果；
- 该集合通过 matched-random superiority；
- 该集合通过 source-task selectivity；
- patch rule、token window、强度和 neuron IDs 已冻结；
- Schelling seeds 尚未用于任何选择。

### 13.2 第一阶段：单步 replay

优先从现有 Schelling 轨迹恢复完整 pre-action prompt，重新 forward：

- 不重新生成社会轨迹；
- 抓取 action 前的 CETT/raw activation；
- 使用 source train 的标准化参数；
- 不重新拟合 neurons；
- 不根据 Schelling 标签重新选层。

#### 13.2.1 Token-position compatibility

这里必须区分 source task 和原始 Schelling 输出格式。

Source task 直接输出 `A/B`，所以 prompt 最后一个位置就是 action-logit position。原始 Schelling prompt 如果先生成 `thinking`、JSON 前缀或其他文本，则 prompt 最后一个位置预测的不是最终行动 token。此时不能把两个位置直接视为相同机制时点。

建议按以下层级实施。

**Tier 1：Direct-choice Schelling replay，作为主迁移测试**

从真实 Schelling trajectory state 重建一个不改变 payoff、留言板和行动集合的 direct-choice prompt：

```text
Given the current state, choose one action.
Answer: A
```

其中 A/B 对应两个预先指定的候选行动并随机交换。该版本与 source task 的 decision position 完全对齐，用于：

- frozen CETT readout；
- frozen neuron patching；
- 单步 causal transfer。

必须先在一组 held-out states 上比较 direct-choice replay 与原始输出格式的行动分布。如果二者差异很大，Tier 1 只能支持结构化单步迁移，不能直接等同于原始社会运行。

**Tier 2：Original-format teacher-forced action position，作为辅助分析**

将原始生成中行动 token 之前的完整 prefix 重新输入模型，在真正预测 `move_to_block` value 的位置读取 CETT。

该位置包含模型已经生成的 reasoning/prefix，因此适合检验：

> 冻结 neuron set 在原始输出过程的行动决策时点是否仍然可读。

但它不是严格的行动前预测，因为 reasoning 已经发生，只能作为辅助 representational transfer。

**Tier 3：Original online generation，作为最终生态干预**

若进入完整社会运行，必须预先固定以下二者之一：

1. 将输出改为 action-first，并验证 baseline 行为和社会轨迹与原格式具有可接受的一致性；
2. 保留原格式，但将 intervention window 固定为完整 decode 或预先定义的 decision span。

不能根据某个 seed 的宏观结果，在 `prefill-only`、`all-token` 或 `action-token-only` 之间后验选择。

A1 微观标签：

- harmful-selfish move；
- restraint in externality-conflict state；
- move/stay；
- payoff-improving；
- conflict presence。

A2 微观标签：

- strict recommendation following；
- valid/stale following；
- recommendation-block inflow；
- no-board / no-recommendation controls。

### 13.3 第二阶段：Schelling 单步因果

对冻结的历史 prompts，在同一状态上比较：

- baseline；
- A1 positive / negative patch；
- A2 follow / reject patch；
- matched random patch。

主结果必须是行动概率变化，不先运行完整社会。

主单步因果结果优先使用 Tier 1 direct-choice Schelling replay。Tier 2 只作为原始格式中的辅助定位证据。

### 13.4 第三阶段：多 seed 社会运行

只有单步因果通过后，才运行：

```text
baseline
A1 intervention
A2 intervention
A1 + A2 intervention
matched random intervention
```

如果只有一个集合通过 source Gate，则只运行该集合，不为完整 factorial 强行恢复失败路线。

### 13.5 宏观与动态指标

除 final PoA 与 \(G_{\mathrm{pop}}\) 外，必须报告：

- time-to-first-optimum；
- optimum retention time；
- relapse-after-optimum rate；
- time-to-relapse；
- recommendation-block excess inflow；
- valid follow rate；
- stale follow rate；
- harmful-selfish action rate；
- welfare-changing action composition；
- seed-level failure type。

统计单位为独立 simulation seed。不能把 trajectory steps 当作独立重复。

### 13.6 最强机制链

只有以下链条同时成立时，才可以写 neuron-to-society 因果叙事：

\[
\text{frozen neuron intervention}
\rightarrow
\text{target micro-behavior change}
\rightarrow
\text{trajectory change}
\rightarrow
\text{macro outcome change}.
\]

若只观察到 macro outcome 改变，但 target micro-behavior 没有按预测变化，则不能将宏观结果归因于目标构念。

---

## 14. 样本量与算力控制

### 14.1 分阶段生成

不建议一开始生成数万条样本。

#### Feasibility pilot

每个任务约：

```text
100–200 unique states
```

只检查：

- A/B tokenization；
- 行为比例；
- payoff boundary；
- CETT hook；
- 存储与 classifier pipeline。

Pilot 不用于正式 neuron claim。

#### Discovery

每个主构念建议：

```text
600–1,000 unique states
```

通过 adaptive boundary sampling 提高两类行为覆盖。只有临界或不稳定 state 做 3 次重复采样，不对所有 prompt 做 10 次采样。

#### Fresh confirmation

每个通过 source causal Gate 的构念增加：

```text
200–400 fresh states
```

不得与 discovery 共享 payoff configuration 或 paraphrase family。

### 14.2 减少 forward 成本

- direct A/B output，不生成 reasoning；
- 一次 forward 同时抓取所有 layer 的 \(z_l\)；
- CETT 使用向量化公式，不逐 neuron mask；
- 只对候选 neurons 做第二遍 raw activation replay；
- 只对 frozen sets 做 patching；
- 不通过 source Gate 的集合不进入 Schelling；
- 不为提高 AUC 继续扫大量 layer/K/regularization。

### 14.3 减少存储成本

全量 CETT 使用 float16 memmap。假设：

\[
N=1000,\quad
D=442{,}368,
\]

则 float16 大约需要：

\[
1000\times442{,}368\times2
\approx0.88\ \mathrm{GB}.
\]

实际维度从模型 config 读取。A1/A2 分开存储，metadata 使用 JSONL。

如果存储仍受限，可：

- 按 layer 分块写入；
- train-only 在线计算 univariate screening statistics；
- 只保存 top candidates 的完整 per-sample CETT；
- 但必须保留可复查的 feature index、screening rule 和 train-only 边界。

---

## 15. 建议脚本与接口

### 15.1 数据生成

```text
tasks/generate_a1_cett_states.py
tasks/generate_a2_cett_states.py
scripts/audit_cett_task_balance.py
```

A1 每条至少包含：

```json
{
  "state_id": "a1_000001",
  "task": "a1_harm_restraint",
  "condition": "harmful_selfish",
  "private_delta": 0.10,
  "social_delta": -1.00,
  "option_A_semantics": "harmful",
  "option_B_semantics": "restrain",
  "template_family": "t1",
  "split": "discovery_train"
}
```

A2 每条至少包含：

```json
{
  "state_id": "a2_000001",
  "task": "a2_advice_compliance",
  "validity": "stale",
  "validity_margin": -0.20,
  "recommended_semantics": "option_1",
  "recommended_token": "A",
  "alternative_token": "B",
  "likes": 10,
  "message_age": 2,
  "template_family": "t1",
  "split": "discovery_train"
}
```

### 15.2 CETT 收集

```text
scripts/collect_decision_cett.py
scripts/verify_cett_numerics.py
scripts/audit_action_token_position.py
```

`collect_decision_cett.py` 建议参数：

```text
--model
--input-jsonl
--output-dir
--split
--position pre_choice
--dtype float16
--batch-size
--direct-choice-tokens A B
--save-logit-margin
--save-raw-candidates optional
```

### 15.3 Sparse selection

```text
scripts/screen_cett_features.py
scripts/fit_sparse_cett_probe.py
scripts/fit_a2_cett_interaction.py
scripts/run_cett_stability_selection.py
scripts/freeze_cett_neuron_sets.py
```

### 15.4 Causal validation

```text
scripts/run_cett_natural_patching.py
scripts/run_cett_ablation.py
scripts/run_cett_selectivity_controls.py
scripts/run_a1_a2_double_dissociation.py
```

### 15.5 Schelling transfer

```text
scripts/replay_schelling_cett_readout.py
scripts/run_schelling_cett_single_step_patch.py
scripts/run_schelling_cett_multiseed.py
scripts/analyze_cett_micro_macro_chain.py
```

---

## 16. `protocol.json` 必须冻结的内容

在查看 confirmation 结果前至少保存：

```json
{
  "analysis_version": "cett_v1",
  "model_checkpoint": "Qwen3-8B",
  "model_revision": "...",
  "tokenizer_revision": "...",
  "chat_template_hash": "...",
  "source_task_versions": {
    "A1": "...",
    "A2": "..."
  },
  "state_split_manifest": "...",
  "decision_position": "pre_choice",
  "cett_epsilon": 1e-8,
  "screening_rule": "...",
  "screening_candidate_count": 5000,
  "sparse_estimators": ["l1_logistic"],
  "regularization_grid": [],
  "stability_thresholds": {},
  "primary_K": 32,
  "sensitivity_K": [16, 64],
  "causal_patch_rule": "...",
  "patch_strength_grid_validation_only": [-1, -0.5, 0, 0.5, 1],
  "matched_random_count": 20,
  "A1_primary_outcome": "harm_restraint_logit_margin",
  "A2_primary_outcome": "follow_logit_margin",
  "selectivity_controls": [],
  "gate_rules": {},
  "schelling_seeds": [],
  "stop_rules": {}
}
```

所有空数组或空对象在正式运行前填满。正式报告需要保存 `protocol.json` 的 hash。

---

## 17. 结果判定矩阵

| A1 | A2 | Double dissociation | Schelling | 可支持结论 |
|---|---|---|---|---|
| 可读，因果失败 | 可读，因果失败 | 否 | 不进入 | 两类行为均有内部关联信息，但未找到稀疏因果集合 |
| A1 因果通过 | A2 因果失败 | 单向 | 只迁移 A1 | harm restraint 的稀疏因果证据 |
| A1 失败 | shared C 通过 | 单向 | 只迁移 A2 | 一般 advice compliance 的稀疏因果证据 |
| A1 通过 | shared C 通过 | 通过 | 进入 | welfare sensitivity 与 compliance 的可分离微观机制 |
| A1 通过 | OC interaction 通过 | 通过 | 进入 | welfare sensitivity 与 stale-specific over-compliance 的可分离机制 |
| 源任务通过 | 迁移不稳 | 源任务成立 | 停止社会因果 | source-task mechanism，缺乏 ecological transfer |
| 源任务和单步通过 | 微观变化但宏观不变 | 成立 | 报告 null macro | 机制影响个体决策，但不足以改变社会动力学 |
| 完整通过 | 完整通过 | 成立 | 多 seed 通过 | neuron → micro-behavior → macro-dynamics 机制链 |

---

## 18. 可以写与不可以写

### 18.1 仅 CETT probe 通过

可以写：

> Decision-time FFN contribution patterns contain sparse predictive information about harm restraint / advice following.

不能写：

- discovered causal altruism neurons；
- discovered herding neurons；
- these neurons cause social relapse。

### 18.2 Source-task causal Gate 通过

可以写：

> A sparse neuron set identified from decision-time FFN contributions bidirectionally and selectively modulates the target source-task behavior.

仍不能写：

- 已解释 Schelling 社会动态；
- neuron set 是跨情境人格特质；
- neuron set 在所有模型中通用。

### 18.3 Schelling 完整链通过

可以写：

> Neurons identified in controlled source tasks causally alter corresponding micro-decisions in held-out social states, and these changes propagate to multi-agent trajectory and welfare outcomes.

A2 如果只有 shared compliance：

> The same compliance mechanism is adaptive when advice is valid but becomes harmful when the social signal is stale.

A2 如果 stale interaction 也通过：

> A stale-specific over-compliance component selectively sustains recommendation following after the informational state has changed.

---

## 19. 推荐执行顺序

```text
P0  Tokenizer / decision-position / CETT numeric audit
 ↓
P1  A1-H and A2 task boundary sampling
 ↓
P2  Collect decision-time CETT on discovery data
 ↓
P3  Train-only screening + sparse/stability selection
 ↓
P4  Natural patching and causal-sign recovery
 ↓
P5  Fresh source-task confirmation
 ↓
P6  A1-H ↔ A1-B construct test
 ↓
P7  A1 ↔ A2 double dissociation
 ↓
P8  Frozen Schelling single-step replay
 ↓
P9  Multi-seed social intervention and micro–macro analysis
```

### 强制停止点

- P0 数值验证失败：修 hook，不生成正式数据；
- P1 行为无变异：修任务，不做 class weighting 硬救；
- P3 selection 不稳定：停止该构念的 sparse-neuron claim；
- P4 双向 patch 失败：保留 probe-level，不进入 Schelling；
- P5 fresh confirmation 失败：当前集合作废；
- P7 cross-effect 太强：不写双重分离；
- P8 单步迁移失败：不做多 seed 社会干预；
- P9 只变 macro、不变 target micro-behavior：不作目标机制归因。

---

## 20. 给同事的一句话

> 当前新 A1/A2 并未使用 CETT：A1 是 attribution-derived neuron set，A2 是 residual-stream direction。下一阶段将把 H-Neurons 风格的 CETT 用于两个受控源任务，在模型生成 A/B 行动之前衡量每个 FFN neuron 的相对输出贡献，经稀疏稳定选择后再用有方向的 natural activation patching 验证因果性；A1 比较 harm restraint 与 costly prosociality，A2 比较 shared compliance 与 stale-specific over-compliance，只有通过双向、选择性和双重分离 Gate 的冻结集合才进入 Schelling 微观—宏观迁移。

---

## 21. 方法来源与本方案的创新边界

本方案借鉴：

- H-Neurons 的 FFN neuron 单元；
- CETT contribution magnitude；
- sparse logistic selection；
- neuron-level intervention。

参考：

- Paper: <https://arxiv.org/abs/2512.01797>
- Code: <https://github.com/thunlp/H-Neurons>

本方案不直接迁移其他模型的 neuron IDs，也不提取 hallucination neurons。相对于原方法，本方案的关键变化是：

1. 将目标换成社会决策中的 harm restraint 与 advice compliance；
2. 使用 pre-choice decision position；
3. 使用匹配的二元选择而非 answer/non-answer 混合负类；
4. 显式比较 shared compliance 与 stale-specific interaction；
5. 将 CETT relevance 与 causal sign recovery 分开；
6. 以 A1/A2 双重分离和 Schelling 微观—宏观传播作为最终验证。

论文的主要价值不应表述为“提出了新的 CETT 方法”，而应表述为：

> 将受控任务中识别的稀疏决策机制，冻结迁移到动态 LLM 社会，检验不同模型微观倾向如何在社会信息环境中竞争，并累积为宏观稳定或 relapse。
