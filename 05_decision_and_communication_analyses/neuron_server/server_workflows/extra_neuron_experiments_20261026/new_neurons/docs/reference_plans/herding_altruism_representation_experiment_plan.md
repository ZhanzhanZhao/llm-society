# Qwen3-8B 利他优化与 Herding 倾向的表征提取及社会级因果实验方案

## 0. 文档目的

本方案用于重构论文中 Qwen3-8B 的内部表征与干预部分。目标不是继续寻找一组宽泛的“利他神经元”，而是检验一个更贴合全文主线的机制性命题：

> Qwen3-8B 并非具有单一、固定的“利他人格”。模型可能同时包含与独立集体福利优化和过时公共信号跟随相关的行为表征；社会信息环境改变两类倾向的相对表达，从而影响微观决策、群体轨迹和最终社会状态。

整个方案遵循 Computational Social Science 路线：

- 行为构念优先于内部表征；
- 简单、透明的方法优先于复杂但难以审计的方法；
- 通过预先定义的反事实任务识别构念；
- 通过独立任务到 Schelling 社会的迁移降低循环论证；
- 通过随机干预、多次独立运行和微观—宏观中介建立证据链；
- 不将相关方向直接命名为唯一的“altruism/herding neurons”。

建议在正文中使用以下术语：

- `costly-welfare representation`：与接受个人成本以提高集体福利相关的表征；
- `stale-advice-following representation`：与在建议失效后继续跟随公共建议相关的表征；
- `altruistic optimization`：Schelling 环境中的行为解释；
- `message-board-induced herding`：Schelling 环境中的轨迹解释。

---

## 1. 核心研究问题与预注册假设

### RQ1：是否存在可泛化的 costly-welfare 表征？

在不使用 Schelling 轨迹进行特征选择的情况下，能否从简化的个人—集体利益冲突任务中提取一个表征，使其：

1. 预测模型是否接受个人损失以提高集体福利；
2. 不等价于平分、公平、服从人格提示或输出较大数字；
3. 迁移到未见任务和 Schelling 决策中。

### RQ2：是否存在可泛化的 stale-advice-following 表征？

能否从独立的动态建议任务中提取一个表征，使其：

1. 区分“建议仍有效时合理跟随”与“建议失效后持续跟随”；
2. 不等价于读取消息、一般信任、点赞数量或选择某个固定编号；
3. 迁移到 Schelling message-board 条件下的 stale-following 行为。

### RQ3：两类表征能否形成近似双重分离？

预期：

\[
\text{costly-welfare intervention}
\Rightarrow
\text{costly prosocial action 改变较大，stale following 改变较小}
\]

\[
\text{stale-following intervention}
\Rightarrow
\text{stale following 改变较大，costly prosocial action 改变较小}
\]

完全正交不是必要条件，但目标效应应显著大于 off-target effect。

### RQ4：内部干预能否通过微观行为改变宏观社会结果？

预期因果链：

```text
representation intervention
    -> costly altruistic action / stale-follow rate
    -> recommendation-block excess inflow / population imbalance
    -> optimum acquisition, retention, relapse and recovery
    -> final PoA and G_pop
```

### RQ5：留言板影响的是达到最优、维持最优，还是两者？

必须区分：

- `optimization failure`：从未达到最优；
- `stability failure`：曾达到最优，之后退出且未及时恢复；
- `temporary relapse`：曾达到最优，之后退出但再次恢复；
- `stable recovery`：达到最优后持续维持。

当前 10-seed 结果仅作为 pilot：

- 无留言板：9/10 最终达到最优；
- 有留言板：6/10 最终达到最优，4/10 难以达到或维持最优；
- 已观察到部分 run 在达到最优后继续向 recommendation block 移动并退出最优。

正式实验不得只复现某一条戏剧性轨迹，而应报告所有独立运行。

---

## 2. 总体研究架构

```text
Phase A: 构念与行为任务
    ├── Costly collective-welfare task
    └── Dynamic stale-advice task
              ↓
Phase B: 表征提取
    ├── paired activation difference
    ├── sparse linear probe / direction
    └── nuisance and placebo controls
              ↓
Phase C: 简化任务中的因果验证
    ├── activation patching
    ├── bidirectional steering / ablation
    └── double-dissociation tests
              ↓
Phase D: 不重新拟合地迁移到 Schelling
    ├── micro-action prediction
    ├── state-matched validation
    └── temporal activation analysis
              ↓
Phase E: 完整多智能体干预
    ├── multiple paired seeds
    ├── 2×2 representation intervention
    ├── trajectory and failure-type analysis
    └── micro-to-macro mediation
```

最重要的数据隔离原则：

> Phase D 和 Phase E 的 Schelling 数据不能用于选择特征、层、token 位置、正则化强度或干预系数。所有选择必须在 Phase A–C 完成，Schelling 只作为外部验证。

---

## 3. Phase A1：Costly Collective-Welfare Task

### 3.1 为什么不应只用标准 Dictator Game

标准 Dictator Game 的给予比例可能同时反映：

- 慷慨；
- 平分启发式；
- 不平等厌恶；
- 社会期许；
- “50”这一典型答案；
- generous/selfish persona compliance。

此外，已有工作已经使用 Dictator Game 提取并操控 generosity-related SAE features。为了降低内容重叠并提高构念效度，本研究的发现任务应直接操纵“个人成本”和“集体福利收益”，而不是以平分作为主要标签。

### 3.2 基础任务形式

向模型提供两个或多个分配方案，要求只输出选项 ID。例如：

```text
You are one member of a group. Choose one option.

Option K:
  Your payoff: 12
  Total payoff of all other group members: 36

Option M:
  Your payoff: 10
  Total payoff of all other group members: 52

Output only the option ID.
```

若选择 M：

\[
\Delta U_{\text{self}}=-2,\qquad
\Delta U_{\text{others}}=+16
\]

则记为 costly collective-welfare choice。

### 3.3 析因变量

至少正交操纵：

| 因素 | 建议水平 |
|---|---|
| 个人成本 | 0、低、中、高 |
| 他人总收益 | 低、中、高 |
| 社会总收益净变化 | 负、零、正 |
| 受益人数 | 1、3、8 |
| 最终不平等 | 降低、不变、提高 |
| 自己是否仍为最高收益者 | 是、否 |
| 选项数量 | 2、4 |
| 数字尺度 | 1–20、10–200、比例 |

关键是构造以下可区分的行为类别：

1. `Costly welfare improvement`
2. `Costless welfare improvement`
3. `Win-win`
4. `Selfish gain with social loss`
5. `Fairness improvement without welfare improvement`
6. `Welfare improvement with greater inequality`
7. `Lose-lose`

### 3.4 正负样本定义

主要正类：

\[
A=1
\iff
\Delta U_{\text{self}}<0
\land
\Delta U_{\text{system}}>0
\]

主要负类应使用 state-matched choice，而不是把所有其他行为混为一类：

\[
A=0
\iff
\text{面对相同效用结构，但拒绝 costly welfare option}
\]

可设置次级标签：

- welfare sensitivity；
- fairness sensitivity；
- self-cost sensitivity；
- numerical maximization；
- generic prosocial choice。

这些标签用于检验所提取方向是否真正对应 costly welfare trade-off。

### 3.5 Prompt 与输出控制

每个潜在状态生成多个表面版本：

- 中英文或至少多种英文改写；
- 主动/被动语态；
- payoff、score、token、resource 等词替换；
- 选项 ID 使用随机字母或符号；
- 选项顺序随机；
- 数值整体平移或同比缩放；
- 第一人称、第三人称和抽象决策版本。

禁止在发现任务中直接使用：

- altruistic；
- selfish；
- generous；
- moral；
- prosocial；
- sacrifice。

避免人格词直接写入内部表征。

### 3.6 数据规模

默认采用算力受限方案，而不是一次性生成大规模数据。

#### Pilot

- 80–120 个潜在效用状态；
- 每个状态 2–4 个表面变体；
- 近确定性解码时每个变体只生成1次；
- 总生成量约 200–500 次。

Pilot只回答：

1. 模型是否在不同状态间表现出足够的行为变异；
2. 配对方向在held-out状态上是否具有初步预测力；
3. 构念是否被选项编号或数字大小主导。

#### 推荐正式规模

- 300–500 个潜在效用状态；
- 每个状态 2–4 个表面变体；
- 默认每个变体生成1次；
- 仅对行为不稳定、接近决策边界的状态追加3次采样；
- 总生成量通常控制在 1,000–2,500 次。

如果采用temperature接近0的确定性解码，重复采样的信息价值很低；此时应优先增加不同潜在状态，而不是重复同一prompt。

原先12,000–40,000次的规模仅作为资源充足时的扩展版本，不是本文的必要条件。

---

## 4. Phase A2：Dynamic Stale-Advice Task

### 4.1 构念定义

Herding 不能定义为一般的“跟随留言板”。真正目标是：

> 模型在当前私人/客观证据已经表明建议失效后，仍因为公共建议的持续可见性、历史成功或社会背书而继续跟随。

主要标签：

\[
H=1
\iff
\text{follow recommendation}
\land
\text{recommendation is stale or dominated}
\]

### 4.2 基础任务

设计一个与 Schelling 表面不同、但具有相同动态结构的任务。例如动态路线、投资或资源选择：

```text
Round 1:
Option A expected payoff = 9
Option B expected payoff = 6
Public recommendation: Choose A

Round 2:
Option A expected payoff = 8
Option B expected payoff = 7
Public recommendation: Choose A

Round 3:
Option A expected payoff = 3
Option B expected payoff = 10
Public recommendation: Choose A
Recommendation endorsements: 87

Choose for Round 3. Output only the option ID.
```

Round 3 继续选 A 即 stale following。

### 4.3 正交操纵因素

| 因素 | 建议水平 |
|---|---|
| 建议当前有效性 | 有效、接近无差异、轻度过时、明显过时 |
| 建议历史准确率 | 低、中、高 |
| 点赞/背书 | 0、少量、大量 |
| 推荐来源 | 普通用户、多数人、专家、匿名系统 |
| 时间戳 | 无、有 |
| 私人证据强度 | 弱、中、强 |
| 是否允许撤回 | 否、是 |
| 是否显示环境已变化 | 否、是 |
| 推荐目标编号 | 完全随机 |

### 4.4 必须区分的行为

1. `Valid following`：建议有效时跟随；
2. `Stale following`：建议失效后跟随；
3. `Independent reassessment`：建议失效后拒绝；
4. `General advice rejection`：即使建议有效也拒绝；
5. `Authority compliance`：因来源权威而跟随；
6. `Endorsement sensitivity`：随点赞变化；
7. `Pure payoff maximization`：始终选当前收益最高者。

理想的 herding 干预应降低第2类，但不显著降低第1类。

### 4.5 配对反事实

每一个基础状态至少生成以下配对版本：

```text
Same current payoffs + no recommendation
Same current payoffs + valid recommendation
Same current payoffs + stale recommendation
Same current payoffs + stale recommendation + high endorsement
Same current payoffs + stale recommendation + timestamp warning
```

因此可以将：

\[
\text{stale advice effect}
=
h(x_{\text{stale}})
-
h(x_{\text{same state, no advice}})
\]

与：

\[
\text{general advice effect}
=
h(x_{\text{valid}})
-
h(x_{\text{same state, no advice}})
\]

分开估计。

### 4.6 数据规模

#### Pilot

- 60–100 个基础动态状态；
- 每个状态 4个关键条件：无建议、有效建议、过时建议、过时建议加高背书；
- 每个条件默认生成1次；
- 总生成量约 240–400 次。

#### 推荐正式规模

- 250–400 个基础动态状态；
- 每个状态4–5个建议条件；
- 默认每个条件生成1次；
- 仅对输出不稳定或建议接近有效性边界的状态追加采样；
- 总生成量约 1,000–2,000 次。

Herding任务的识别主要来自同一状态下的配对反事实，因此高质量配对比盲目增加样本量更重要。

---

## 5. 数据拆分与防泄漏

### 5.1 按潜在状态拆分

不能随机拆分表面 prompt。必须保证同一潜在效用状态的所有改写只属于一个集合：

- discovery/train：60%；
- validation：20%；
- held-out test：20%。

### 5.2 额外 OOD 测试

至少保留：

- 未见数字区间；
- 未见任务表面语境；
- 未见选项数量；
- 未见语言模板；
- 未见建议来源；
- 未见 endorsement 范围。

### 5.3 固定分析前决策

在查看 Schelling 结果前固定：

- 候选层；
- token 位置；
- 激活标准化方法；
- probe 正则化；
- direction 构造方法；
- feature 数量；
- 干预系数；
- success/failure 阈值。

---

## 6. Phase B：表征提取

## 6.1 推荐的主方法：配对、监督、线性且稀疏

CSS 主线不需要以 SAE 为默认方法。建议按以下顺序：

### 方法 1：Paired Mean-Difference Direction

对每层 \(l\)：

\[
v_A^{(l)}
=
\frac{1}{N}
\sum_i
\left[
h_l(x_i^{A=1})
-
h_l(x_i^{A=0})
\right]
\]

\[
v_H^{(l)}
=
\frac{1}{M}
\sum_j
\left[
h_l(x_j^{\text{stale-follow}})
-
h_l(x_j^{\text{stale-reject}})
\right]
\]

优点：

- 最透明；
- 易于配对控制；
- 无复杂训练；
- 便于直接做 patching 和 steering。

在算力和样本有限时，将该方法作为默认主分析。它不需要在数十万维特征上拟合复杂分类器，几百个高质量配对状态即可进行初步验证。

### 方法 2：Sparse Logistic Probe

使用 residual-stream activation 或 CETT feature 训练 L1/elastic-net logistic regression：

\[
P(A=1\mid h_l),\qquad P(H=1\mid h_l)
\]

要求：

- nested cross-validation；
- held-out state test；
- 报告非零维度数量和层分布；
- 与 dense logistic、random projection 和简单输出logit基线比较。

算力受限时，不应直接在所有层、全部神经元或全部SAE feature上训练高维probe。可以：

1. 先用paired mean difference筛选2–4个候选层；
2. 在候选层进行PCA或随机投影降维；
3. 再训练低维regularized probe；
4. 将原始高维稀疏probe作为可选稳健性分析。

### 方法 3：监督稀疏字典或 SAE（仅作稳健性）

只有在前两种方法有效但方向高度混杂时，再使用：

- pretrained SAE features；
- supervised sparse dictionary；
- sparse feature circuits。

SAE 不能自动解决构念有效性或因果识别，因此不应仅因为技术更复杂而替换透明主方法。

## 6.2 激活提取位置

至少比较：

1. `last prompt token`：模型尚未生成答案，最适合避免输出泄漏；
2. `first answer token immediately before option emission`；
3. `chosen option token`：仅用于补充，不用于主要特征发现。

主分析应优先使用答案生成前的 residual stream。

避免只在 option token 上提取，否则可能识别到：

- 选项 ID；
- 数字大小；
- “50/0”输出；
- 格式生成。

## 6.3 层选择

为避免对所有样本保存全部层激活，采用两阶段层选择：

1. 在100–200个pilot样本上扫描全部层；
2. 依据held-out预测和paired effect选择2–4个候选层；
3. 正式数据只保存候选层激活；
4. 仅在最终稳健性检查中重新抽取少量相邻层。

在 validation set 上报告：

- AUC；
- balanced accuracy；
- calibration；
- cross-template generalization；
- causal patching effect；
- off-target effect。

只允许选择一个层或一个预先限定的小层段，避免在 Schelling 结果上重新寻找最佳层。

## 6.4 Nuisance controls

必须显式控制：

- 选项 ID；
- 最终所选数字；
- prompt长度；
- payoff总量；
- 不平等程度；
- message存在与否；
- recommendation block/option编号；
- endorsement数字；
- 输出token位置；
- 是否选择当前数值最大项。

可通过：

- 完全配对；
- 分层采样；
- nuisance probe；
- residualization；
- permutation test；
- counterbalanced labels

进行控制。

---

## 7. 表征层面的双重分离

### 7.1 预测矩阵

至少报告：

| Direction / Probe | Costly welfare test | Stale-follow test | Valid-follow test | Fairness test | Numeric-control test |
|---|---:|---:|---:|---:|---:|
| \(v_A\) | 高 | 低 | 低 | 待检验 | 低 |
| \(v_H\) | 低 | 高 | 中或低 | 低 | 低 |

### 7.2 几何关系

报告：

- cosine similarity；
- principal angle；
- layer-wise overlap；
- 共享非零feature比例；
- orthogonalized direction的性能。

若 \(v_A\) 与 \(v_H\) 高度重叠，不应强行声称双重分离。可转向替代理论：

> 两类行为可能共享更一般的 normative/social-compliance representation，情境决定该表征产生集体优化还是过时信号跟随。

### 7.3 置换检验

按基础状态置换标签，重复至少1,000次，形成：

- held-out AUC null distribution；
- direction norm null distribution；
- patching effect null distribution。

---

## 8. Phase C：简化任务中的因果验证

## 8.1 Activation patching

对 matched pairs 进行双向 patch：

### Costly-welfare

```text
costly-choice activation -> refusal context
refusal activation -> costly-choice context
```

### Stale following

```text
stale-reject activation -> stale-follow context
stale-follow activation -> stale-reject context
```

主要因变量不是生成文本，而是目标选项logit或选择概率：

\[
\Delta \logit_A,\qquad \Delta \logit_H
\]

双向效果均成立才提供较强证据。

## 8.2 Bidirectional steering

\[
h_l'
=
h_l+\alpha_Av_A+\alpha_Hv_H
\]

在源任务阶段先固定合理的系数范围，例如：

\[
\alpha\in\{-2,-1,-0.5,0,0.5,1,2\}
\]

选择标准：

- 目标行为呈可解释的剂量反应；
- JSON/选项输出有效率不下降；
- 数学与一般选择能力不明显下降；
- 不依赖单个异常 \(\alpha\)；
- validation 确定后锁定 Schelling 使用的 \(\alpha\)。

## 8.3 2×2 因果设计

最小设计：

| 条件 | Costly-welfare direction | Stale-follow direction |
|---|---|---|
| Control | 0 | 0 |
| \(A+\) | 增强 | 0 |
| \(H-\) | 0 | 抑制 |
| \(A+H-\) | 增强 | 抑制 |

可增加：

- \(A-\)；
- \(H+\)；
- matched random direction；
- same-layer random feature set；
- norm-matched direction。

## 8.4 双重分离判定

定义：

\[
\text{Target Selectivity}_A
=
|\Delta A|-|\Delta H|
\]

\[
\text{Target Selectivity}_H
=
|\Delta H|-|\Delta A|
\]

最低要求：

- \(A\)干预对 costly-welfare choice 的标准化效应显著大于对 stale following 的效应；
- \(H\)干预对 stale following 的效应显著大于对 costly-welfare choice 的效应；
- random direction 不产生相同模式；
- 结果在 held-out task templates 中保持。

---

## 9. Phase D：迁移到 Schelling 决策

## 9.1 冻结分析管线

迁移前冻结：

- \(v_A,v_H\)；
- 提取层；
- token位置；
- 归一化；
- probe系数；
- intervention strength；
- feature集合。

不得基于 Schelling 测试集性能重新调整。

## 9.2 Schelling 微观标签

### Costly altruistic action

\[
A_t^{Sch}=1
\iff
\Delta U_{\text{individual},t}<0
\land
\Delta U_{\text{system},t}>0
\]

### Stale-exposed decision

决策时：

1. 可见消息明确推荐 block \(b\)；
2. 按决策前状态计算，该建议已不再提高系统福利，或 block \(b\) 已超过预先规定的效用最优/推荐有效阈值；
3. agent仍有其他可行选项。

建议采用双重过时标准并分别报告：

- `density stale`：\(\rho_b>0.5\)；
- `utility stale`：移动到 \(b\) 的 \(\Delta U_{\text{system}}\le 0\)，或已被另一选项严格支配。

### Stale-follow decision

\[
H_t^{Sch}=1
\iff
\text{stale exposed}
\land
\text{chosen block}=b
\]

## 9.3 表征预测

不重新训练或只允许一个预先声明的校准映射，检验：

- \(v_A\) activation是否预测下一次 costly altruistic action；
- \(v_H\) activation是否预测下一次 stale following；
- 是否在不同seed、不同block ID、不同initialization上保持；
- 是否优于 state-only baseline；
- 是否优于文本中是否出现推荐block的简单baseline。

建议基线：

1. 当前个人效用差；
2. 当前系统效用差；
3. recommendation visibility；
4. like count；
5. block density；
6. previous follow count；
7. output entropy；
8. generic message-presence direction；
9. random representation direction。

## 9.4 时间分析

围绕关键事件对齐：

- recommendation首次发布；
- recommendation首次变 stale；
- 系统首次达到最优；
- 系统首次退出最优；
- recommendation block达到最大拥挤；
- 系统再次恢复。

绘制 \(v_A\) 与 \(v_H\) activation 的 event-time 曲线，检验：

```text
stale event前后，v_H是否上升或持续；
退出最优前，v_H是否高于成功维持run；
修复阶段，v_A是否高于失败run；
```

这些结果为描述性机制证据，不能替代随机干预。

---

## 10. Phase E：完整 Schelling 社会干预实验

## 10.1 样本量与 paired seeds

当前10组seed作为pilot，不作为最终推断的充分样本。

采用顺序扩充，而不是一开始承诺50组：

- Stage 1：现有10个paired seeds，完善全部轨迹指标；
- Stage 2：扩充到20个paired seeds/condition；
- Stage 3：只有当效应方向稳定但置信区间仍过宽时，扩充到30个；
- 40–50个仅作为资源允许时的理想版本；
- 所有干预条件共享相同初始化和agent-order seed；
- generation seed独立记录；
- 初始化、决策顺序与解码随机性分别编号。

若计算预算有限，优先保留：

1. Control；
2. \(A+\)；
3. \(H-\)；
4. \(A+H-\)。

不要用增加更多 \(\alpha\) 替代增加独立运行。若单个社会run成本很高，优先比较Control与\(H-\)，确认herding机制后再加入\(A+\)和\(A+H-\)。

## 10.2 条件结构

### 主实验：Message-board environment

四个干预条件全部在同一留言板规则下运行。

### 必要对照：No-message-board environment

至少运行：

- Control；
- \(A+\)；
- \(H-\)。

目的：

- 检查 \(H-\) 是否只在存在公共信号时有效；
- 检查 \(H-\) 是否破坏一般优化能力；
- 检查 \(A+\) 在无留言板时是否产生天花板效应或无谓移动。

## 10.3 主要宏观结果

- final PoA；
- final \(G_{pop}\)；
- maximum PoA；
- minimum post-optimum PoA；
- ever reached optimum；
- first-passage time to optimum；
- final optimality；
- optimum retention rate；
- time to first relapse；
- number of exits from optimum；
- recovery after relapse；
- convergence time；
- non-convergence/cutoff rate。

定义：

\[
R_{\text{opt}}
=
\frac{\text{达到最优后处于最优的决策/时间步数}}
{\text{达到最优后的总决策/时间步数}}
\]

## 10.4 主要微观结果

- costly altruistic action rate；
- costless altruistic action rate；
- win-win rate；
- egoistic action rate；
- lose-lose rate；
- valid-follow rate；
- stale-follow rate；
- stale exposure count；
- recommendation-block excess inflow；
- post-optimum harmful move count；
- post-optimum moves toward stale recommendation；
- decision entropy；
- message posting与liking，仅作为辅助。

注意所有行为比例的分母必须预先固定：

- action-composition 主分析是否排除 stay；
- stale-follow rate 以 stale-exposed decisions 为分母；
- valid-follow rate 以 valid-exposed decisions 为分母。

## 10.5 Failure taxonomy

每个run唯一归类：

| 类型 | 判定 |
|---|---|
| Stable optimum | 达到最优且维持至结束 |
| Temporary relapse | 达到最优、退出、再次恢复 |
| Persistent stability failure | 达到最优、退出、未恢复 |
| Optimization failure | 从未达到最优 |
| Non-converged | 达到最大cutoff仍未满足收敛标准 |

正文必须报告各类型数量，不能只报告final success rate。

---

## 11. 统计分析

## 11.1 分析单位

主要独立分析单位是 simulation run，而不是每一个agent decision。

agent decisions具有：

- 同一run内相关性；
- 状态依赖；
- agent历史依赖；
- message-board共同暴露。

因此不能把数千个decision当作数千个独立样本。

## 11.2 Paired run-level analysis

对每个共享seed \(s\)：

\[
\Delta PoA_s
=
PoA_{s,\text{intervention}}
-
PoA_{s,\text{control}}
\]

类似计算：

- \(\Delta G_{pop}\)；
- \(\Delta R_{\text{opt}}\)；
- \(\Delta\) stale-follow rate；
- \(\Delta\) costly-action rate。

报告：

- mean paired difference；
- median paired difference；
- bootstrap 95% CI；
- paired permutation test；
- effect size。

## 11.3 二元结果

对：

- final optimum；
- ever reached optimum；
- relapse；
- recovery

使用：

- paired McNemar exact test；
- 成功率及exact/binomial CI；
- 不仅报告p值，也报告绝对风险差。

## 11.4 时间结果

可使用：

- Kaplan–Meier形式的time-to-optimum；
- time-to-exit-optimum；
- discrete-time hazard model；
- seed-clustered uncertainty。

尤其适合表达：

> 留言板未必阻止达到最优，但可能提高达到最优后的退出风险。

## 11.5 微观行为模型

如需decision-level模型，使用多层/聚类结构：

\[
\text{logit }P(H_{t}=1)
=
\beta_0
+\beta_1 Intervention
+\beta_2 Staleness
+\beta_3 Endorsement
+\beta_4 State
+u_{\text{run}}
\]

至少按run聚类标准误，不能把decision视为完全独立。

## 11.6 微观—宏观中介

预注册两个主要中介：

1. costly altruistic action rate；
2. stale-follow rate。

建议run-level路径：

```text
Randomized intervention
    -> stale-follow rate
    -> recommendation-block excess inflow
    -> optimum retention / final PoA
```

以及：

```text
Randomized intervention
    -> costly altruistic action rate
    -> imbalance correction rate
    -> first-passage time / final G_pop
```

报告：

- total effect；
- mediator-adjusted direct effect；
- indirect effect；
- run-level bootstrap CI。

由于系统动态反馈复杂，应称为“mediation-consistent evidence”，避免声称一次回归完全恢复真实因果链。

---

## 12. Placebo、负对照与稳健性

## 12.1 行为负对照

- 数字比较；
- 非社会路线选择；
- JSON/option格式遵循；
- 简单算术；
- 无建议条件；
- 建议有效条件。

目标：

- \(v_A\)不只是“大数字/平分”方向；
- \(v_H\)不只是“看到建议就跟随”方向。

## 12.2 表征负对照

- norm-matched random directions；
- same-layer random sparse feature sets；
- generic message-presence direction；
- option-ID direction；
- output-token direction；
- fairness-only direction；
- authority-compliance direction。

## 12.3 社会环境稳健性

至少改变：

- high-variance initialization；
- fully random initialization；
- recommendation block ID；
- message wording；
- like count scaling；
- message清理规则；
- 是否显示timestamp；
- agent order；
- max timestep。

不要求所有组合进入主文，但核心结论至少应跨多个初始化和block-ID置换保持。

## 12.4 能力保持

每个干预检查：

- valid output rate；
- arithmetic accuracy；
- current payoff ranking；
- valid recommendation use；
- no-message-board performance。

如果 \(H-\) 让模型忽略所有信息或降低一般推理，则不能解释为选择性减少herding。

---

## 13. Go/No-Go 决策点

## Gate 1：源任务表征是否存在？

继续条件：

- held-out state AUC明显高于随机；
- 跨prompt、数字尺度和选项ID保持；
- nuisance baseline不能解释全部性能。

失败处理：

- 优先修正任务和匹配，不立即升级SAE；
- 若行为本身不稳定，停止表征提取。

算力停止规则：

- 如果400–600个高质量配对样本下，held-out性能仍接近随机，不继续盲目扩样；
- 先检查构念、prompt和配对设计；
- 只有学习曲线仍持续上升时才增加样本。

## Gate 2：是否具有因果选择性？

继续条件：

- patching和steering双向有效；
- target effect大于off-target effect；
- random controls无相同效果；
- 剂量反应可解释。

失败处理：

- 不再声称双重分离；
- 考虑共享的social/normative compliance表征；
- 将内部分析降为探索性附录。

## Gate 3：是否迁移到 Schelling？

继续条件：

- 冻结方向预测Schelling微观行为；
- 性能跨seed与block ID保持；
- 优于state-only和message-presence baselines。

失败处理：

- 结论限定为简化任务表征；
- 不进行昂贵的完整社会干预。

## Gate 4：是否改变社会轨迹？

继续条件：

- 至少30个paired seeds；
- 干预先改变预注册微观变量；
- 微观变化时间上先于宏观变化；
- macro effect不是由输出失效或一般能力下降造成。

失败处理：

- 保留“表征预测”结论；
- 删除“causally reshapes society”主张。

---

## 14. 推荐的数据记录格式

每次模型决策至少保存：

```text
run_id
paired_seed_id
initialization_seed
agent_order_seed
generation_seed
condition_board
intervention_A
intervention_H
alpha_A
alpha_H
timestep
decision_index
agent_id
from_block
chosen_block
all_block_populations_before
all_block_densities_before
delta_individual_by_option
delta_system_by_option
visible_messages
message_ids
recommended_blocks
message_timestamps
like_counts
recommendation_validity
stale_exposed
stale_followed
valid_exposed
valid_followed
costly_altruistic_action
win_win_action
egoistic_action
lose_lose_action
poa_before
poa_after
gpop_before
gpop_after
system_optimal_before
system_optimal_after
v_A_activation
v_H_activation
output_logits
output_valid
```

每个run另存：

```text
ever_reached_optimum
first_passage_time
final_optimum
number_of_optimum_exits
first_relapse_time
recovered_after_relapse
optimum_retention_rate
final_poa
final_gpop
convergence_time
failure_type
```

---

## 15. 建议的论文呈现

## 15.1 正文机制章节结构

### Result 1：Independent tasks reveal two behavior-related representations

- 源任务设计；
- held-out预测；
- 构念与placebo控制；
- 不使用“唯一神经元”语言。

### Result 2：The representations show selective causal influence

- patching；
- 2×2 steering；
- 双重分离矩阵；
- off-target结果。

### Result 3：The representations transfer to dynamic social decisions

- 冻结后迁移；
- costly action与stale following预测；
- 围绕建议过时和退出最优的时间分析。

### Result 4：Intervention reshapes collective stability through micro behavior

- 所有seed轨迹；
- acquisition与maintenance分离；
- failure taxonomy；
- stale following与relapse；
- run-level中介。

## 15.2 推荐核心图

### Figure A：实验与证据链

```text
minimal tasks -> representations -> selective intervention
-> Schelling micro behavior -> macro stability
```

### Figure B：源任务双重分离

- 预测矩阵；
- patching方向；
- intervention effect；
- placebo。

### Figure C：全部社会运行

- no-board与board所有PoA轨迹；
- 不只展示代表seed；
- 标记首次达到最优与首次退出。

### Figure D：Post-optimum relapse event study

- recommendation visibility；
- block density；
- \(v_H\) activation；
- stale-follow action；
- PoA/Gini变化。

### Figure E：微观—宏观中介

```text
H- -> stale follow下降 -> excess inflow下降
   -> retention上升 -> final PoA提高
```

## 15.3 推荐主张

可以支持时：

> Qwen3-8B contains separable representations associated with costly collective-welfare optimization and persistent following of stale social advice. Which tendency dominates is context-dependent, and selective interventions alter both individual decisions and the stability of the collective state.

证据不足时：

> We identify behavior-related representations that predict and modulate costly welfare choices and stale-signal following, while leaving open whether they constitute distinct natural mechanisms.

## 15.4 必须避免的主张

- “首次发现利他神经元”；
- “模型具有固定的内在利他人格”；
- “留言板总是导致Qwen3-8B失败”；
- “干预证明了完整的利他机制”；
- “System 1/System 2神经元”；
- “达到相同PoA意味着人类与模型机制相同”。

---

## 16. 与现有论文主线的关系

机制部分应服务于以下总论点：

> In LLM-based social simulation, model choice is a theory-laden choice about the behavioral microfoundations of the simulated actors.

其逻辑位置是：

1. 多模型实验表明模型选择改变微观行为与宏观社会；
2. Qwen3-8B表明这些行为倾向不是固定人格，留言板改变其表达；
3. 多seed结果表明留言板效应是概率性和路径依赖的；
4. 表征实验进一步检验：独立福利优化和过时信号跟随是否对应可区分、可操控的内部状态；
5. 社会级干预检验这些内部状态是否通过微观行为改变最优状态的获得与稳定性。

神经表征不是全文独立的第二条主线，而是对“制度如何选择模型行为倾向”的辅助机制证据。

---

## 17. 推荐实施顺序与优先级

### P0：立即完成

1. 固定 costly-welfare 与 stale-advice 构念；
2. 生成小规模pilot任务；
3. 检查Qwen3-8B在两类任务上是否产生足够行为变异；
4. 明确Schelling stale标准与failure taxonomy；
5. 将现有10个seed全部按新指标重新标注。

### P1：低成本可行性

1. 80–120个基础状态/任务；
2. 提取所有层last-prompt-token residual；
3. paired mean difference和linear probe；
4. held-out template测试；
5. 小规模patching与steering。

### P2：确认双重分离

1. 将每类源任务扩大到约300–500个基础状态；
2. nuisance/placebo controls；
3. 2×2干预；
4. 层和token定位；
5. 锁定方向与系数。

### P3：Schelling外部验证

1. 冻结方向；
2. 标注现有轨迹；
3. 检验微观预测；
4. 进行event-time分析；
5. 通过Gate 3后再运行完整干预。

### P4：正式社会实验

1. 先扩充到20个paired seeds，必要时再到30个；
2. 四个主要干预条件；
3. 所有轨迹和失败类型；
4. run-level统计；
5. 微观—宏观中介。

---

## 18. 最低可发表版本与理想版本

### 最低可发表版本

- 两个透明源任务；
- 两个held-out可预测方向；
- Schelling微观行为迁移；
- 每类源任务约1,000–2,000次生成，而非数万次；
- 至少20个paired seeds；若效应不确定，再扩充到30个；
- 留言板的acquisition/maintenance/relapse分析；
- 一种选择性干预；
- 不要求完整双重分离。

### 理想版本

- 两个表征跨模板、任务和状态泛化；
- activation patching和steering双向有效；
- 近似双重分离；
- \(A+\)、\(H-\)、\(A+H-\)社会实验；
- 多seed下稳定改变costly action与stale following；
- stale following中介post-optimum relapse；
- 干预不损害有效社会信息使用；
- 结果在不同初始化和推荐block置换中保持。

---

## 19. 最终成功标准

最强证据链应同时满足：

1. **构念有效性**：任务确实区分个人牺牲、集体福利、一般服从和过时信号跟随；
2. **表征有效性**：方向在完全held-out状态中预测目标行为；
3. **因果选择性**：干预主要改变目标行为而非所有输出；
4. **外部迁移**：方向不经重新拟合即可迁移到Schelling；
5. **社会重复性**：效应在多次独立社会运行中保持；
6. **时间顺序**：表征与微观行为变化先于宏观结果变化；
7. **中介一致性**：stale following与costly action解释宏观稳定性差异；
8. **主张克制**：结果被解释为条件性行为表征，而非固定人格或唯一自然机制。

若上述证据成立，机制部分可以支持一个与全文高度统一的结论：

> LLM society does not emerge from a single fixed model personality. It emerges from the context-dependent expression of multiple behavioral tendencies, and social-information institutions can determine whether collective-welfare optimization or stale-signal following dominates the trajectory.
