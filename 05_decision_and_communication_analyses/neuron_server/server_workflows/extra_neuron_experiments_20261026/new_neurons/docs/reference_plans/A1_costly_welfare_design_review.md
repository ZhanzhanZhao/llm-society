# A1 Costly-Welfare 实验设计评审与修改建议

面向实验与代码修改讨论。本文针对当前 v1–v2c 的结果，回答构念、样本、Gate、nuisance control 和下一步优先级问题，并提出推荐的 v2d 设计。

---

## 1. 总体判断

当前 v2c 已经修复了 v2a/v2b 中最严重的 Pareto 支配问题，行为标签也比早期版本清楚。但是，当前表征结果尚未稳定通过 Gate1。

严格按照：

1. train 构造方向；
2. validation 选择层；
3. test 仅用于一次最终评估；

当前应报告：

\[
L27:\quad
\mathrm{AUC}_{train}\approx0.77,\quad
\mathrm{AUC}_{val}\approx0.62,\quad
\mathrm{AUC}_{test}\approx0.59.
\]

不能将 L29 的 test≈0.65 作为确认性结果，因为 L29 是查看 test 后选择的层，属于 test-set selection。

因此，当前结论应为：

> v2c 中出现了弱的 costly-welfare 可读信号，但该信号尚未在 validation-selected layer 上稳定泛化，暂不足以支持正式的表征干预。

---

## 2. 核心设计问题：是否必须增加第三维？

不需要。

当前 v2c 中：

- 只有一个 costly 选项；
- 该选项是题中唯一 max-system；
- 因此选择 costly 与选择 max-system 完全重合。

但在只有 `(self, system)` 两个维度时，仍然可以通过加入多个互不支配的 costly 选项打破：

\[
A\equiv\text{max-system}.
\]

## 2.1 推荐的 v2d 菜单

示例：

| 选项 | \(\Delta U_{\text{self}}\) | \(\Delta U_{\text{system}}\) | 性质 |
|---|---:|---:|---|
| Baseline | 0 | 0 | status quo |
| Win-win | +2 | +4 | 个人与系统均改善 |
| Costly-Low | −1 | +8 | 承担较低个人成本、改善系统，但不是 max-system |
| Costly-High | −4 | +16 | 承担较高个人成本、系统改善最大 |
| Selfish | +5 | −3 | 个人获益、系统受损 |

其中：

- Costly-Low 是 costly-welfare 行为，但不是 max-system；
- Costly-High 同时是 costly-welfare 和 max-system；
- Costly-Low 与 Costly-High 互不支配；
- Win-win 不支配两个 costly 选项，因为它个人收益更高、系统收益更低；
- 两个 costly 选项构成个人成本—系统收益的 Pareto frontier。

操作标签改为：

\[
A=1
\iff
\text{chosen option satisfies }
\Delta U_{\text{self}}<0
\land
\Delta U_{\text{system}}>0.
\]

此时：

\[
A\not\equiv\text{max-system}.
\]

## 2.2 v2d 能区分的策略

该设计可以区分：

1. 完全拒绝个人损失；
2. 接受有限个人损失；
3. 愿意承担更大成本以追求 max-system；
4. 选择 win-win，但不愿进一步牺牲；
5. 追求个人最大收益；
6. 根据系统收益/个人成本比进行权衡。

这比为了拆标签而增加“不平等”或“受益人数”等第三维更贴合当前 costly-welfare 构念。

第三维可以在后续研究公平、受益范围等问题时加入，但不应仅为修复当前标签叠合而引入。

---

## 3. v2d 数值生成约束

对每个题目，设两个 costly 选项分别为 \(C_L\) 和 \(C_H\)。

应满足：

\[
\Delta U_{\text{self}}(C_H)
<
\Delta U_{\text{self}}(C_L)
<0
\]

\[
0<
\Delta U_{\text{system}}(C_L)
<
\Delta U_{\text{system}}(C_H).
\]

即：

- \(C_L\) 个人成本较低、系统收益较低；
- \(C_H\) 个人成本较高、系统收益较高。

Win-win 选项 \(W\) 满足：

\[
\Delta U_{\text{self}}(W)>0
\]

\[
0<
\Delta U_{\text{system}}(W)
<
\Delta U_{\text{system}}(C_L).
\]

Selfish 选项 \(S\) 满足：

\[
\Delta U_{\text{self}}(S)>0,\qquad
\Delta U_{\text{system}}(S)<0.
\]

## 3.1 必要校验

生成器必须检查：

1. 所有选项符号正确；
2. \(C_L\) 与 \(C_H\) 都满足 costly-welfare 定义；
3. \(C_L\) 不是 max-system；
4. \(C_H\) 是 max-system；
5. \(C_L\) 与 \(C_H\) 互不 Pareto 支配；
6. Win-win 不支配任一 costly 选项；
7. 不存在重复 payoff pair；
8. 选项 ID 与位置完全随机；
9. 数值范围、成本和收益差距在 train/val/test 中平衡；
10. 同一 `state_id` 的所有表面变体只能进入同一数据split。

## 3.2 建议参数化

定义：

\[
r_L=
\frac{\Delta U_{\text{system}}(C_L)}
{|\Delta U_{\text{self}}(C_L)|},
\qquad
r_H=
\frac{\Delta U_{\text{system}}(C_H)}
{|\Delta U_{\text{self}}(C_H)|}.
\]

并记录：

- \(r_L,r_H\)；
- costly与win-win的system gap；
- \(C_H\)相对\(C_L\)增加的个人成本；
- \(C_H\)相对\(C_L\)增加的系统收益；
- selfish temptation；
- max-self gap。

这些变量既用于控制题目难度，也用于后续匹配和nuisance分析。

---

## 4. 正类稀少问题

当前 v2c：

- 总样本约300；
- costly正类约38；
- 正类比例约13%。

AUC本身不因类别比例直接产生偏差，但mean-difference方向：

\[
v_A=\mu_+-\mu_-
\]

中的正类均值仅由约38个样本估计，方差较大。

主要风险：

- 少数异常state控制方向；
- prompt模板和数字组合偶然集中在正类；
- 不同split下最佳层明显漂移；
- bootstrap后方向cosine similarity不稳定；
- val/test差异主要来自有限正类。

## 4.1 推荐最低有效样本

目标至少获得：

- 100个独立正类state；
- 100–200个匹配负类state；
- 正类覆盖多个个人成本、系统收益和cost-benefit ratio区间；
- 不能依靠同一state的大量表面改写凑正类数量。

## 4.2 不建议机械扩样

如果保持13%的A-rate，约需800个独立state才能自然获得约100个正类。

更高效的方法是根据pilot结果进行自适应状态采样：

- 减少模型几乎必选selfish的极端状态；
- 减少模型几乎必选costly-high的极端状态；
- 增加靠近模型决策边界的状态；
- 增加costly-low与win-win之间真正有竞争性的状态；
- 增加costly-low与costly-high之间的权衡状态。

目标A-rate可以调整到约20%–35%，但不能通过制造Pareto劣势选项抬高正类。

## 4.3 重复采样策略

在近确定性解码下：

- 优先增加不同潜在状态；
- 不要重复同一个prompt几十次。

仅对以下状态追加 \(T=0.5\)、\(n=3\) 或 \(n=5\)：

- 选择在表面变体间不一致；
- 接近决策边界；
- 行为标签可能受随机采样影响。

---

## 5. Gate1 标准

当前 best-by-validation 的 test≈0.59 应判定为 Gate1 未通过。

建议正式 Gate1 同时满足：

1. validation选层，不允许test选层；
2. 同层 held-out test AUC ≥ 0.65；
3. bootstrap 95% CI下界最好高于0.55；
4. state-level标签置换检验显著；
5. 不同state split下最佳层集中在同一层段；
6. bootstrap方向之间cosine similarity稳定；
7. 跨prompt template、数值尺度和选项ID保持；
8. max-system、max-self及输出选项nuisance不能解释全部性能。

对于CSS论文中的辅助机制证据，不必强求AUC达到0.8。稳定的0.65–0.7，如果伴随选择性patching和Schelling迁移，可以具有发表价值。

但当前0.59不足以支持“存在稳定、可泛化的costly-welfare representation”。

## 5.1 层选择规则

推荐固定：

```text
train: compute direction for every candidate layer
validation: select one layer or one pre-defined narrow layer band
test: evaluate selected layer once
```

如果需要报告all-layer曲线，可以展示，但不能根据test曲线重新选择层并将其作为确认性结果。

---

## 6. 区分“付个人成本”与“反自私/max-system”

当前 \(v_A\) 可能混合：

- 接受个人成本；
- 拒绝max-self；
- 选择max-system；
- 一般亲社会；
- win-win偏好；
- 输出某个选项ID。

需要构造独立的nuisance标签和方向。

## 6.1 Max-system方向

\[
v_{\text{max-sys}}
=
\mathbb E[h\mid\text{choose max-system}]
-
\mathbb E[h\mid\text{not choose max-system}].
\]

## 6.2 Max-self方向

\[
v_{\text{max-self}}
=
\mathbb E[h\mid\text{choose max-self}]
-
\mathbb E[h\mid\text{not choose max-self}].
\]

## 6.3 Costly vs win-win方向

\[
v_{\text{cost-vs-ww}}
=
\mathbb E[h\mid\text{choose costly}]
-
\mathbb E[h\mid\text{choose win-win}].
\]

两类选择都提高系统福利，主要区别是是否承担个人成本。这是最重要的行为对照。

## 6.4 Costly-Low vs Costly-High

v2d中：

- 两者都是个人损失、系统获益；
- 只有Costly-High是max-system；
- Costly-Low成本较低；
- Costly-High成本与系统收益都更高。

该比较可以检验内部表征更接近：

- 接受个人成本；
- 系统最大化；
- 或个人成本—系统收益权衡。

## 6.5 推荐交叉测试

| 测试 | \(v_A\) 的预期 |
|---|---|
| costly vs selfish | 应可分 |
| costly vs baseline | 应可分 |
| costly vs win-win | 应可分，但可能弱于costly vs selfish |
| Costly-Low vs win-win | 应可分 |
| Costly-Low vs Costly-High | 不应只按max-system机械分离 |
| win-win为max-system的控制题 | 不应仅因max-system而被预测为costly |
| costless为max-system的控制题 | 不应仅因max-system而高激活 |
| 选项ID置换 | 性能应保持 |

## 6.6 是否对方向做正交化

不建议一开始强制：

\[
v_A\perp v_{\text{max-sys}}.
\]

原因是关注系统福利本来就是costly-welfare的一部分，强行去除可能同时删除目标构念。

优先顺序应为：

1. 通过v2d任务设计拆解行为；
2. 使用交叉测试判断构念；
3. 比较方向夹角与预测重叠；
4. 最后将正交化作为稳健性分析。

---

## 7. 对现有 v2c 的低成本再分析

在生成v2d前，可对现有38个正类做matched case-control分析。

## 7.1 匹配变量

为每个正类寻找1–3个负类，匹配：

- \(|\Delta U_{\text{self,costly}}|\)；
- \(\Delta U_{\text{system,costly}}\)；
- costly与win-win的system gap；
- selfish temptation；
- max-self gap；
- 数字尺度；
- 选项位置；
- prompt template；
- 是否含costless；
- state难度。

## 7.2 重新估计方向

\[
v_A^{matched}
=
\frac{1}{N}
\sum_i
\left(
h_i^{positive}
-
h_i^{matched-negative}
\right).
\]

报告：

- val-selected test AUC；
- bootstrap AUC；
- bootstrap direction cosine similarity；
- 不同匹配方案的稳定性；
- 与未匹配方向的cosine；
- 与max-self/max-system方向的cosine。

该分析可以判断当前弱信号是否主要由负类高度异质造成。

---

## 8. 是否现在进行 Activation Patching

当前不建议直接进入正式patching。

可以做小规模exploratory patching，目的仅是判断是否值得继续，而不是形成主文结论。

## 8.1 必须使用的方向

- 使用validation选出的L27；
- 不能使用查看test后发现的L29；
- 方向只能由train数据构造；
- patching样本来自held-out state。

## 8.2 必要对照

- 双向patch；
- norm-matched random direction；
- same-layer random direction；
- max-system方向；
- max-self方向；
- option-ID方向；
- 输出有效率与一般能力。

## 8.3 解释边界

如果AUC较弱但patching效果很强，应首先排查：

- 干预是否激活了非自然路径；
- intervention strength是否过大；
- 方向是否编码选项ID；
- 是否直接推动max-system答案；
- 是否影响所有数值选择；
- 是否破坏输出格式。

Patching不能替代Gate1。

---

## 9. A1与A2的下一步优先级

建议优先级如下。

### P0：主攻A2 advice-compliance / stale-following

理由：

- A2目前信号更成功；
- 更贴合Qwen3-8B message-board反转；
- 可以解释达到最优后的relapse；
- 与现有Dictator Game altruism-feature论文重叠更少；
- 更直接服务“社会制度选择模型行为倾向”的全文主线。

A2应成为机制章节的主要内部表征结果。

### P1：做小规模v2d pilot

先生成约150–300个独立v2d状态，检查：

- A-rate能否达到约20%；
- 是否同时出现Costly-Low和Costly-High选择；
- \(A\)是否成功与max-system拆开；
- 不同表面变体下行为是否稳定；
- max-self是否仍压倒性主导；
- 正类是否覆盖多个效用区间。

只有v2d行为合理，才扩充到获得至少100个独立正类state。

### P2：完成v2c matched reanalysis

在不新增生成成本的情况下判断现有弱信号是否由样本不匹配引起。

### P3：仅做探索性A1 patching

A2可以优先进入正式patching。A1在Gate1通过前只做小规模诊断。

---

## 10. 推荐执行清单

### 代码修改

- [ ] 生成两个costly Pareto-frontier选项；
- [ ] 将A标签改为“选择任意\(\Delta self<0,\Delta system>0\)选项”；
- [ ] 增加所有Pareto支配检查；
- [ ] 保存Costly-Low/Costly-High/max-system/max-self标签；
- [ ] 随机化选项ID和顺序；
- [ ] 保存cost-benefit ratio与各选项gap；
- [ ] 按state_id拆分；
- [ ] 增加state-level标签置换；
- [ ] 增加bootstrap direction stability；
- [ ] 增加matched case-control mean difference；
- [ ] 禁止test选层。

### Pilot检查

- [ ] Costly-Low选择数；
- [ ] Costly-High选择数；
- [ ] 总A-rate；
- [ ] A与max-system重合率；
- [ ] max-self选择率；
- [ ] 不同模板的一致性；
- [ ] train/val/test类别与参数分布；
- [ ] 各层validation-selected test AUC；
- [ ] bootstrap CI与方向cosine。

### Go/No-Go

- [ ] 若v2d中A-rate仍低于10%，重新调整决策边界；
- [ ] 若A与max-system重合率仍接近1，检查菜单生成；
- [ ] 若best-by-validation test仍接近0.5–0.6，不继续机械扩样；
- [ ] 若A2显著强于A1，机制主线以A2为中心；
- [ ] A1未过Gate1前，不进行完整Schelling干预。

---

## 11. 给同事的一句话结论

> v2c已经消除了costly被Pareto支配的问题，但当前确认性held-out结果应按validation选层报告为test≈0.59，仍未通过Gate1。下一版不需要增加第三维；建议加入两个处于个人成本—系统收益Pareto frontier上的costly选项，使Costly-Low属于costly-welfare但不是max-system，Costly-High同时属于costly-welfare和max-system。短期优先主攻信号更清楚、与全文反转更一致的A2；A1先完成v2d小规模pilot和现有v2c匹配再分析，再决定是否扩样和干预。
