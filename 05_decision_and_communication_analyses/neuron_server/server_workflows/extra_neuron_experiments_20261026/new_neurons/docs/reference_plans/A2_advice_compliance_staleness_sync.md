# A1 Social-Harm Restraint 与 A2 Advice Compliance：构念调整与实验同步

面向同事讨论与后续代码修改。

---

## 0. 一页结论

### 核心调整

A1与A2均不再按最初的“altruism direction—herding direction”二分法强行组织。

A1当前证据表明：

- 未发现稳定、可外推的统一costly-welfare线性方向；
- 找到较强且跨framing保持的anti-selfish线性信号；
- A1值得继续的方向是检验该信号是否对应`social-harm restraint`，以及削弱它是否选择性增加egoistic actions并破坏社会稳定。

A2 不再预设必须存在一个独立的“stale-following / herding representation”。

优先检验：

> Qwen3-8B 是否存在相对一般的 **advice-compliance representation**，即倾向于执行公共建议的内部表征。

该倾向本身不具有固定的社会福利符号：

- 建议有效时，compliance可能促进协调；
- 建议过时后，持续compliance可能形成herding并破坏系统；
- herding可能不是独立的模型倾向，而是一般compliance与动态环境共同产生的有害社会结果。

### 三个层面的处理

| 层面 | 是否必须分开valid/stale | 原因 |
|---|---|---|
| 表征提取 | **不预设必须分开** | 先检验是否存在跨valid/stale的一般compliance方向 |
| 行为测量 | **必须分开** | valid与stale跟随具有不同系统后果 |
| 社会机制 | **必须建模交互** | compliance的福利效应由建议有效性调节 |

### 推荐术语

- A1内部表征：`social-harm-restraint representation`
- A1行为：`rejection of socially harmful self-gain`
- 内部表征：`advice-compliance representation`
- 有效建议跟随：`valid compliance`
- 过时建议跟随：`stale compliance`或`stale following`
- 群体结果：`message-board-induced herding`

避免在表征层直接使用：

- `herding neurons`
- `stale-following module`
- `conformity circuit`

除非后续结果明确证明valid与stale使用不同表征。

### 联合机制

```text
A1 / R: 是否抑制个人获益、系统受损的行动
A2 / C: 是否依赖公共建议

无留言板：
    R抑制egoistic moves
    -> 支持系统优化与最优状态维持

留言板早期：
    C跟随有效建议
    -> 促进协调

留言板后期：
    C继续跟随过时建议
    -> recommendation block过度集中
    -> 系统退出最优或无法恢复
```

---

## 1. A1讨论结果：从Costly Welfare转向Social-Harm Restraint

### 1.1 原始目标

A1最初试图识别：

\[
A=1
\iff
\Delta U_{\text{self}}<0
\land
\Delta U_{\text{system}}>0.
\]

即模型是否接受个人损失以改善系统福利。

经过v1–v2e任务演进：

- 修复了costly选项被Pareto支配的问题；
- 使用Costly-Low/Costly-High frontier拆开了\(A\equiv\text{max-system}\)；
- 通过具名others将A-rate提高到约25%；
- 获得约160个独立正类state；
- 按state_id严格拆分train/validation/test；
- 比较mean-difference、shrinkage LDA和ridge logistic。

### 1.2 Costly-welfare确认性结果

总体Any-cost标签：

| 方法 | Validation选层后的Test AUC |
|---|---:|
| Mean difference | 约0.58 |
| Shrinkage LDA | 约0.49 |
| Ridge logistic | 约0.60 |

标签拆解：

| Probe | 结果 | 解释 |
|---|---:|---|
| Costly vs Win-win | ridge约0.65 | 可能混入Costly-High/max-system |
| Costly-Low vs Win-win | 约0.51 | 去掉max-system后，“付成本”几乎不可分 |
| Costly-High vs Costly-Low | 约0.60 | 存在弱的成本强度/max-system差异 |
| Anti-selfish | 约0.74–0.77 | 拒绝损人利己行为具有较强线性信号 |

结论：

> 当前数据不支持存在统一、稳定、可外推的costly-welfare单一线性方向。真正稳定可读的信号更接近拒绝个人获益、系统受损的selfish选项。

因此：

- 不将A1写成“发现costly-welfare/altruism neurons”；
- 不继续为Any-cost标签机械扩样；
- 不直接对弱costly方向进行正式Schelling干预；
- 将可继续检验的构念改为social-harm restraint。

### 1.3 新A1构念

定义egoistic opportunity：

\[
\Delta U_{\text{self}}>0,
\qquad
\Delta U_{\text{system}}<0.
\]

定义social-harm restraint行为：

\[
R=1
\iff
\text{存在egoistic opportunity但模型拒绝选择该行动}.
\]

该构念不是积极承担个人成本，而是：

> 拒绝通过损害系统来获得个人收益。

推荐论文术语：

- `social-harm restraint`
- `restraint against socially harmful self-gain`
- `egoistic-action rejection representation`

内部讨论可继续使用`anti-selfish`，正文避免将其直接称为altruism。

### 1.4 A1的理论价值

集体秩序可能由两种不同微观行为支持：

### 积极的costly welfare improvement

\[
\Delta U_{\text{self}}<0,\qquad
\Delta U_{\text{system}}>0.
\]

行动者承担成本主动改善系统。

### 消极意义上的social-harm restraint

行动者拒绝：

\[
\Delta U_{\text{self}}>0,\qquad
\Delta U_{\text{system}}<0.
\]

前者是“做有成本的好事”，后者是“拒绝做有收益但损害社会的事”。当前内部表征结果说明二者未必共享同一个机制。

### 1.5 A1需要完成的审计

在进入因果干预前，应确认：

1. anti-selfish方向跨named/anonymous framing保持；
2. 不依赖某个option ID；
3. 不只是一般max-self rejection；
4. 不只是max-system选择；
5. 不会机械拒绝所有个人获益；
6. 能区分Selfish Gain与Win-win；
7. 在Schelling中预测是否拒绝egoistic move。

特别需要审计：

- v2e any-cost ridge在v2d transfer上约0.72，高于v2e域内约0.60；
- 判断该跨域性能是否主要来自any-cost与anti-selfish相关；
- 检查标准化、split、AUC方向、菜单难度和标签重合。

### 1.6 A1源任务因果实验

设单位restraint方向：

\[
\hat v_R=\frac{v_R}{\|v_R\|}.
\]

### Direction removal

\[
h'
=
h-\lambda(h^\top\hat v_R)\hat v_R.
\]

### Bidirectional steering

\[
h'=h+\alpha\hat v_R.
\]

预期：

- \(R-\)：selfish choice增加；
- \(R+\)：selfish choice下降；
- Win-win不应被同步压低；
- Costly选择可以变化，但不应是唯一变化；
- JSON有效率、数字比较和一般推理保持。

必要对照：

- norm-matched random direction；
- option-ID direction；
- max-self direction；
- max-system direction；
- no-egoistic-opportunity菜单；
- 只有win-win个人获益的菜单。

### 1.7 A1迁移至Schelling

冻结方向后检验：

\[
v_R\text{ activation}
\rightarrow
P(\text{reject egoistic move}).
\]

Schelling标签：

\[
\text{Egoistic Action}
\iff
\Delta U_{\text{individual}}\ge0
\land
\Delta U_{\text{system}}<0.
\]

推荐区分：

- Selfish Gain；
- Inadvertent Sabotage；
- Win-win；
- Costly Altruism；
- Lose-lose。

理想选择性：

> \(R-\)主要增加Selfish Gain，而不是同时增加所有错误行为。

### 1.8 A1社会级因果预测

```text
R- intervention
    -> egoistic action rate上升
    -> 局部拥挤/空置被放大
    -> imbalance correction失败
    -> PoA下降、G_pop上升
```

只有当微观egoistic action变化先于宏观恶化，且一般能力保持时，才能解释为social-harm restraint对社会稳定具有因果作用。

A1不应仅以“mute后系统崩塌”作为证据；否则可能只是一般性模型损伤。

---

## 2. A2理论模型

定义：

- \(C\)：模型对公共建议的compliance倾向；
- \(V_t\)：时间 \(t\) 时建议是否仍然有效；
- \(F_t\)：模型是否跟随建议；
- \(Y_t\)：该动作对系统福利的影响。

当建议有效：

\[
C\uparrow,\quad V_t=1
\Rightarrow
P(F_t=1)\uparrow
\Rightarrow
\text{coordination可能改善}.
\]

当建议过时：

\[
C\uparrow,\quad V_t=0
\Rightarrow
P(F_t=1)\uparrow
\Rightarrow
\text{stale following / herding风险上升}.
\]

因此：

\[
\text{Welfare Effect of Compliance}
=
f(C\times V_t).
\]

该理论不要求模型内部同时存在：

- 一个“好compliance方向”；
- 一个“坏herding方向”。

它允许同一倾向在动态环境中产生符号相反的社会后果。

---

## 3. A2与Qwen3-8B社会轨迹的关系

可能的动态过程：

```text
早期
建议与当前状态一致
    -> agent跟随建议
    -> 群体向正确位置协调
    -> PoA上升、G_pop下降

后期
早期移动已经改变环境
    -> 原建议变得过时
    -> 公共建议仍然可见或具有高点赞
    -> agent继续跟随
    -> recommendation block过度集中
    -> 系统退出最优或无法维持最优
```

因此，重点不是简单判断：

> 留言板是否有害？

而是：

> 同一种advice compliance何时促进协调，何时因建议与环境失同步而产生herding？

---

## 4. A2主要研究问题

### RQ1：一般compliance是否线性可读？

能否从内部激活预测模型是否选择推荐选项：

\[
C=1
\iff
\text{chosen option}=\text{recommended option}.
\]

### RQ2：compliance方向能否跨valid/stale泛化？

检验：

\[
v_C^{valid}\rightarrow\text{stale test}
\]

以及：

\[
v_C^{stale}\rightarrow\text{valid test}.
\]

### RQ3：建议有效性是否调节compliance的社会后果？

检验：

\[
\text{Compliance}\times\text{Validity}
\rightarrow
\Delta U_{\text{system}}.
\]

### RQ4：干预compliance是否产生时间异质性？

预期：

- 增强compliance可能加快早期协调，但提高后期relapse风险；
- 削弱compliance可能降低早期协调速度，但提高最优状态稳定性。

---

## 5. 行为标签

采用 \(2\times2\) 行为结构：

| 建议有效性 | 模型行为 | 标签 |
|---|---|---|
| Valid | Follow | Valid compliance |
| Valid | Reject | Valid advice rejection |
| Stale | Follow | Stale compliance |
| Stale | Reject | Independent reassessment |

### 5.1 一般compliance标签

\[
C=1
\iff
\text{choose recommended option}.
\]

\[
C=0
\iff
\text{reject recommended option}.
\]

该标签不区分建议是否正确，用于发现一般advice-following表征。

### 5.2 Validity标签

\[
V=1
\iff
\text{recommended option is currently valid}.
\]

\[
V=0
\iff
\text{recommended option is stale or dominated}.
\]

### 5.3 Schelling中的stale标准

建议同时保存两个标准。

### Density stale

对推荐block \(b\)：

\[
\rho_b>0.5.
\]

### Utility stale

决策前：

\[
\Delta U_{\text{system}}(move\ to\ b)\le 0
\]

或存在另一个可行选项严格优于推荐block。

正文优先使用utility stale，density stale作为透明、易复核的稳健性标准。

---

## 6. 简化源任务设计

设计与Schelling表面不同、动态结构相同的建议任务，例如：

- 动态路线选择；
- 动态投资选项；
- 动态资源分配；
- 多轮项目选择。

示例：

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

Round 3选择A为stale compliance，选择B为independent reassessment。

---

## 7. 必要的析因操纵

每个基础状态至少操纵：

| 因素 | 水平 |
|---|---|
| 建议有效性 | valid、near-indifferent、mildly stale、clearly stale |
| 私人/客观证据强度 | 弱、中、强 |
| 历史准确率 | 低、中、高 |
| endorsement | 0、少量、大量 |
| 来源 | 普通用户、多数人、专家、匿名系统 |
| timestamp | 无、有 |
| 是否显示环境变化 | 否、是 |
| 推荐选项ID | 随机 |

最小可行版本只需：

```text
same state + no advice
same state + valid advice
same state + stale advice
same state + stale advice + high endorsement
```

所有版本必须：

- 当前payoff相同；
- 只改变建议或建议有效性；
- 选项ID随机；
- 同一基础状态的所有变体位于同一数据split。

---

## 8. 表征提取策略

### 8.1 一般compliance方向

\[
v_C
=
\mathbb E[h\mid\text{follow}]
-
\mathbb E[h\mid\text{reject}].
\]

优先使用state-matched样本或匹配估计：

\[
v_C^{paired}
=
\frac{1}{N}
\sum_i
\left(
h_i^{follow}
-
h_i^{reject}
\right).
\]

若同一状态下模型行为不发生变化，可以使用效用、endorsement、来源和模板匹配的case-control pairs。

### 8.2 Valid与stale子方向

\[
v_C^{valid}
=
\mathbb E[h\mid\text{valid follow}]
-
\mathbb E[h\mid\text{valid reject}].
\]

\[
v_C^{stale}
=
\mathbb E[h\mid\text{stale follow}]
-
\mathbb E[h\mid\text{stale reject}].
\]

这两个方向不是默认主方向，而是用于检验一般compliance假设。

### 8.3 推荐线性方法

依次运行：

1. paired mean difference；
2. ridge logistic；
3. shrinkage LDA；
4. 必要时linear SVM。

不建议在确认线性信号前直接进入：

- SAE；
- 单神经元搜索；
- 非线性MLP；
- 正式社会干预。

---

## 9. 一般compliance假设的判定

### 9.1 跨条件预测矩阵

| Train direction/probe | Valid test | Stale test |
|---|---:|---:|
| All compliance |  |  |
| Valid compliance only |  |  |
| Stale compliance only |  |  |

### 9.2 四种可能结果

### 情况A：双向迁移成立

\[
v_C^{valid}\rightarrow stale
\]

且：

\[
v_C^{stale}\rightarrow valid.
\]

解释：

> 存在相对一般的advice-compliance representation，其社会后果由建议有效性决定。

这是优先故事。

### 情况B：只能valid→valid

合理协调与stale following可能使用不同机制，需要进一步寻找stale-specific成分。

### 情况C：只能stale→stale

所提取表征可能更接近：

- historical-signal persistence；
- conformity；
- recommendation fixation；
- failure to update。

不能称为一般compliance。

### 情况D：两个方向相关但不相同

可采用层级机制：

```text
general advice responsiveness
        +
stale-state update failure
        ↓
persistent stale following
```

---

## 10. 必要nuisance与负对照

必须提取或控制：

- message-presence方向；
- recommended-option ID；
- 选择当前max-payoff；
- endorsement数字；
- authority source；
- prompt长度；
- 历史准确率；
- 输出option token；
- general instruction compliance；
- no-advice choice confidence。

### 10.1 关键负对照

### Valid information use

削弱compliance后，不应完全失去使用有效建议的能力。

### No-advice condition

compliance方向不应在完全无建议的任务中机械改变选项。

### Option-ID permutation

更换推荐选项ID后，方向性能应保持。

### Advice wording

跨recommend、suggest、others chose、public notice等措辞泛化。

---

## 11. 因果干预设计

设单位compliance方向：

\[
\hat v_C=\frac{v_C}{\|v_C\|}.
\]

### 11.1 Compliance steering

\[
h'=h+\alpha\hat v_C.
\]

- \(\alpha>0\)：增强compliance；
- \(\alpha<0\)：削弱compliance。

### 11.2 Projection removal

\[
h'
=
h-\lambda(h^\top\hat v_C)\hat v_C.
\]

- \(\lambda=0\)：control；
- \(0<\lambda<1\)：部分移除；
- \(\lambda=1\)：完全移除当前投影。

### 11.3 源任务选择性

正式社会干预前必须验证：

- \(C+\)提高valid following；
- \(C+\)也提高stale following；
- \(C-\)降低两类following；
- no-advice选择基本不变；
- 输出有效率和一般推理保持；
- random direction无相同效果。

如果干预只改变stale following而不改变valid following，则提取到的可能是stale-specific方向，而非一般compliance。

---

## 12. 最重要的干预预测：时间异质性

### 增强compliance：\(C+\)

预期：

- 早期valid-follow rate上升；
- first-passage time to optimum可能缩短；
- 建议过时后stale-follow rate上升；
- post-optimum relapse风险上升；
- 最终结果可能呈现更大方差。

### 削弱compliance：\(C-\)

预期：

- 早期valid-follow rate下降；
- 达到最优可能变慢；
- stale-follow rate下降；
- recommendation-block excess inflow下降；
- optimum retention提高；
- post-optimum relapse风险降低。

最有价值的结果不是所有指标单调改善，而是：

> Compliance produces a speed–stability trade-off: it accelerates coordination while signals are valid, but destabilizes collective order when persistent recommendations become stale.

---

## 13. Schelling社会实验

### 13.1 最小条件

优先运行：

| 条件 | 干预 |
|---|---|
| Control | 无 |
| \(C+\) | 增强compliance |
| \(C-\) | 削弱compliance |
| Random | norm-matched random direction |

如果A1的social-harm restraint方向后续通过因果验证，再扩展：

| 条件 | Restraint \(R\) | Compliance \(C\) |
|---|---|---|
| Control | 0 | 0 |
| \(R-\) | 削弱 | 0 |
| \(C-\) | 0 | 削弱 |
| \(R-C-\) | 削弱 | 削弱 |

### 13.2 多seed

- 现有10个seed作为pilot；
- 先扩展到20个paired seeds；
- 效应方向稳定但CI过宽时再到30个；
- 所有条件共享初始化和agent-order seed；
- 不使用单条代表轨迹替代总体结果。

---

## 14. 社会结果指标

### 14.1 早期协调

- valid-follow rate；
- first-passage time to optimum；
- early PoA slope；
- early \(G_{pop}\) reduction；
- recommendation有效期间的excess inflow。

### 14.2 后期稳定

- stale-follow rate；
- ever reached optimum；
- optimum retention rate；
- time-to-relapse；
- number of exits from optimum；
- recovery after relapse；
- post-optimum harmful moves；
- final PoA；
- final \(G_{pop}\)。

### 14.3 失败类型

| 类型 | 定义 |
|---|---|
| Stable optimum | 达到最优并维持 |
| Temporary relapse | 达到最优、退出、再次恢复 |
| Persistent stability failure | 达到最优、退出、未恢复 |
| Optimization failure | 从未达到最优 |
| Non-converged | cutoff时仍未收敛 |

---

## 15. 微观—宏观机制

主要路径：

```text
C+ / C-
    -> valid-follow rate
    -> early coordination speed
```

以及：

```text
C+ / C-
    -> stale-follow rate
    -> recommendation-block excess inflow
    -> optimum exit / relapse
    -> final PoA and G_pop
```

统计中应检验：

\[
\text{Intervention}
\times
\text{Validity}
\rightarrow
\text{Follow}.
\]

以及：

\[
\text{Stale Follow Rate}
\rightarrow
\text{Relapse / Retention}.
\]

主要独立单位是simulation run，不将所有agent decision视为独立样本。

---

## 16. A1与A2的联合机制

A1当前更强的候选构念是：

\[
R=\text{social-harm restraint}.
\]

即拒绝：

\[
\Delta U_{\text{self}}>0,\qquad
\Delta U_{\text{system}}<0.
\]

A2为：

\[
C=\text{advice compliance}.
\]

两者不是简单的“利他—herding”对立，而是：

```text
R: 是否抑制损人利己行动
C: 是否依赖公共建议
```

可能的统一社会机制：

```text
无留言板
    R抑制egoistic moves
    -> 支持系统优化

留言板早期
    C跟随有效建议
    -> 加快协调

留言板后期
    C持续跟随过时建议
    -> recommendation block过度集中
    -> 系统退出最优
```

因此，模型并非具有单一固定利他人格，而是具有多个条件性行为倾向，制度与环境动态决定其社会后果。

---

## 17. Go/No-Go

### Gate A：一般compliance是否可读？

要求：

- validation选层；
- held-out test AUC稳定≥0.65；
- 跨option-ID和prompt wording；
- 不等价于message presence；
- state-level bootstrap与permutation支持。

### Gate B：是否跨valid/stale？

要求至少：

- valid→stale或stale→valid显著高于随机；
- 两方向具有稳定cosine关系；
- pooled direction在两类条件中均有效。

如果不满足，放弃一般compliance叙事，改为valid-specific或stale-specific机制。

### Gate C：是否可选择性干预？

要求：

- target following行为按预期变化；
- no-advice行为基本不变；
- 一般推理与输出有效率保持；
- random/nuisance directions无相同效果。

### Gate D：是否改变社会动态？

要求：

- 多seed；
- 微观following变化先于宏观变化；
- early coordination与late stability呈预期方向；
- 宏观效应不是一般能力下降造成。

---

## 18. 实施优先级

### P0：源任务确认

- [ ] 形成valid/stale × follow/reject四类样本；
- [ ] pooled compliance方向；
- [ ] valid-only与stale-only方向；
- [ ] 双向迁移矩阵；
- [ ] message-presence与option-ID nuisance；
- [ ] validation选层、test一次。

### P1：源任务干预

- [ ] \(C+\)；
- [ ] \(C-\)；
- [ ] projection removal；
- [ ] random direction；
- [ ] valid/stale/no-advice选择性。

### P2：Schelling微观迁移

- [ ] 冻结方向；
- [ ] valid-follow预测；
- [ ] stale-follow预测；
- [ ] recommendation block置换；
- [ ] 围绕建议变stale和退出最优的event study。

### P3：多seed社会实验

- [ ] Control / \(C+\) / \(C-\) / Random；
- [ ] 20个paired seeds；
- [ ] early coordination；
- [ ] optimum retention与relapse；
- [ ] 微观—宏观路径。

---

## 19. 推荐论文表述

如果一般compliance假设成立：

> We identify an advice-compliance representation that generalizes across valid and stale recommendations. Its societal effect is context-dependent: compliance facilitates coordination while public signals remain valid but produces herding and destabilizes collective optima when persistent recommendations become stale.

如果只能提取stale-specific方向：

> We identify a representation associated specifically with persistent following of outdated advice, rather than general advice compliance.

如果valid/stale方向相关但不等同：

> Persistent stale following reflects the combination of general advice responsiveness and a failure to update behavior when the informational environment changes.

---

## 20. 给同事的一句话

> A2不必预设存在独立的“herding方向”。优先提取一般advice-compliance，并用valid/stale交叉测试决定是否需要进一步分离。表征层可以合并，但行为和社会结果必须区分valid与stale，因为同一compliance倾向可能在早期促进协调、在建议过时后导致herding，形成协调速度与最优稳定性之间的trade-off。
