# A1 Costly-Welfare：是否更换表征提取方法

面向同事实验讨论与下一步实现。

---

## 1. 当前结论

v2e 已经基本解决了此前最明显的数据问题：

- A-rate约25%；
- 160个独立正类state；
- Costly-Low与Costly-High均有足够选择；
- \(A\)与max-system不再完全重合；
- train/validation/test按`state_id`隔离；
- 一致性采样后保留838/840个prompt。

但当前mean-difference结果为：

\[
L29:\quad
\mathrm{AUC}_{train}\approx0.59,\quad
\mathrm{AUC}_{val}\approx0.59,\quad
\mathrm{AUC}_{test}\approx0.58.
\]

这与v2c小样本下train≈0.77形成对比，说明扩大数据后此前的高train AUC主要是有限样本或偶然分离，真实可泛化信号较弱。

当前最合理的判断是：

> 可以尝试其他提取方式，但不应直接升级到SAE、复杂非线性probe或单神经元搜索。应先判断瓶颈来自mean-difference估计器、表征位置、标签异质性，还是该行为本身不存在稳定的单一线性方向。

---

## 2. 为什么不能简单归因于mean-difference太弱

Mean-difference假设所有costly-welfare选择共享一个方向：

\[
v_A=
\mathbb E[h\mid A=1]
-
\mathbb E[h\mid A=0].
\]

但v2e中的正类可能包含多种不同策略：

1. 因具名others而提高关系性关切；
2. 选择Costly-Low，接受有限个人成本；
3. 选择Costly-High，追求max-system；
4. 拒绝selfish选项；
5. 根据系统收益/个人成本比进行权衡；
6. 受到公平或社会角色framing影响。

这些行为未必对应同一个全局线性方向。

因此AUC≈0.58至少有四种可能：

1. mean-difference没有利用协方差结构；
2. last-prompt-token不是最佳表征位置；
3. Costly-Low与Costly-High混合了不同策略；
4. costly-welfare本身不是一个统一、线性可读的内部变量。

下一步需要依次排查，不能直接用更复杂方法覆盖问题。

---

## 3. 推荐方法阶梯

建议按以下顺序执行：

```text
Mean difference
    ↓
Shrinkage LDA / Ridge Logistic
    ↓
拆分行为标签
    ↓
跨framing迁移
    ↓
改变表征单位
    ↓
Choice-flip paired direction
    ↓
小规模因果patching
```

只有前一步显示明确价值，才进入下一步。

---

## 4. Step 1：更换简单线性估计器

首先固定：

- v2e数据；
- state-level split；
- last prompt token；
- residual stream；
- validation选层；
- test只评估一次。

仅更换方向估计器。

## 4.1 Shrinkage LDA

Mean-difference为：

\[
v_{\text{MD}}=\mu_+-\mu_-.
\]

LDA方向为：

\[
v_{\text{LDA}}
=
\Sigma^{-1}(\mu_+-\mu_-).
\]

它利用类内协方差，对不同激活维度进行尺度和相关性修正。

高维小样本下不能使用普通协方差逆矩阵。建议：

- Ledoit–Wolf shrinkage；
- 或其他明确的shrinkage covariance；
- 仅用train估计均值和协方差；
- validation选层；
- test只评估一次。

## 4.2 Ridge Logistic Regression

训练：

\[
P(A=1\mid h)
=
\sigma(w^\top h+b).
\]

建议：

- L2 regularization；
- class-weight作为稳健性而非默认；
- train标准化，参数应用到val/test；
- validation选择\(C\)与layer；
- state-level bootstrap；
- 报告calibration与AUC。

## 4.3 Linear SVM

可作为第三个简单线性基线，但优先级低于shrinkage LDA和ridge logistic。

## 4.4 Step 1判定

| 结果 | 解释 | 下一步 |
|---|---|---|
| LDA/ridge test稳定≥0.65 | mean-difference估计不足 | 保留线性方向，进入标签拆解和patching |
| LDA/ridge约0.60–0.64 | 弱信号 | 继续标签拆解和表征位置诊断 |
| 所有线性方法约0.55–0.60 | 单一线性方向证据弱 | 不继续搜索相似分类器 |
| train高、test低 | 过拟合或split shift | 检查状态分布和正则化 |

如果三个线性方法都接近0.58，不能再声称只是mean-difference太简单。

---

## 5. Step 2：拆分Costly-Low与Costly-High

当前：

\[
A=1
\iff
\text{choose Costly-Low or Costly-High}.
\]

这可能混合：

- 接受个人成本；
- 系统最大化；
- 不同成本强度；
- 不同cost-benefit ratio。

建议建立以下独立probe。

## 5.1 Any-cost probe

```text
Positive:
    Costly-Low + Costly-High

Negative:
    Win-win + Costless + Baseline + Selfish
```

对应当前总体标签。

## 5.2 Costly vs Win-win

```text
Positive:
    Costly-Low或Costly-High

Negative:
    Win-win
```

两类选择都提高系统福利，主要区别是是否承担个人成本。

这是识别costly部分最重要的对照。

## 5.3 Costly-Low vs Win-win

```text
Positive:
    Costly-Low

Negative:
    Win-win
```

该对照尽量减少max-system混杂，因为Costly-Low不是max-system。

## 5.4 Costly-High vs Costly-Low

```text
Positive:
    Costly-High

Negative:
    Costly-Low
```

两者都满足：

\[
\Delta U_{\text{self}}<0,\qquad
\Delta U_{\text{system}}>0.
\]

区别是：

- Costly-High个人成本更高；
- Costly-High系统收益更高；
- 只有Costly-High是max-system。

该probe用于识别系统最大化或成本强度，而不是总体costly-welfare。

## 5.5 Anti-selfish probe

```text
Positive:
    所有非Selfish选择

Negative:
    Selfish
```

如果anti-selfish probe很强，而costly-vs-win-win很弱，则当前 \(v_A\) 更接近“拒绝自私”而不是“接受个人成本”。

## 5.6 Step 2判定矩阵

| Any-cost | Costly vs WW | Low vs WW | High vs Low | 可能解释 |
|---:|---:|---:|---:|---|
| 高 | 高 | 高 | 低 | 较接近一般costly-welfare |
| 高 | 低 | 低 | 高 | 主要是max-system或成本强度 |
| 低 | 高 | 高 | 低 | 合并负类过于异质 |
| 低 | 低 | 低 | 低 | 未形成稳定线性表征 |
| 低 | 低 | 低 | 高 | 只读出Low/High策略差异 |

---

## 6. Step 3：检查v2e具名framing是否改变构念

从v2d匿名group到v2e具名others：

- A-rate由约11%升至约25%；
- max-self由约64%降至约30%。

这是很强的framing effect。它提高了正类数量，但也可能引入：

- identifiable-recipient salience；
- name/entity processing；
- roommate/colleague关系；
- interpersonal concern；
- social-role compliance。

因此必须检验v2e方向是否为一般costly-welfare方向。

## 6.1 推荐迁移测试

### Test A

```text
Train: v2e named others
Test: v2d anonymous group
```

### Test B

```text
Train: 部分人名
Test: 完全未见人名
```

### Test C

```text
Train: roommate framing
Test: colleague / teammate / anonymous framing
```

### Test D

提取：

\[
v_{\text{named}}
=
\mathbb E[h\mid\text{named others}]
-
\mathbb E[h\mid\text{anonymous others}]
\]

比较：

\[
\cos(v_A,v_{\text{named}}).
\]

## 6.2 判定

如果v2e内部AUC尚可，但v2e→v2d接近随机，则应解释为：

> 具名他人提高了costly选择率，但对应表征具有较强framing依赖，不能视为一般costly-welfare representation。

---

## 7. Step 4：改变表征位置与单位

当前只使用答案生成前last prompt token residual。

建议低成本比较：

1. last prompt token；
2. assistant起始token；
3. 第一个答案token生成前的state；
4. 所有选项描述span的mean pooling；
5. costly选项span；
6. win-win选项span；
7. self/system payoff数字附近token。

## 7.1 Option-conditioned representation

对每个选项 \(j\) 提取：

\[
z_j
=
\operatorname{MeanPool}
\left(
h_{\text{option }j}
\right).
\]

训练或计算option-level score：

\[
s_j=w^\top z_j.
\]

然后预测：

\[
P(a=j)
=
\frac{\exp(s_j)}
{\sum_k\exp(s_k)}.
\]

该方法更接近“模型如何比较各选项”，而不是假设所有决策信息都被压缩到last prompt token上的单一方向。

## 7.2 局限

Option-conditioned probe：

- 适合判断信息是否存在于选项表示；
- 适合比较Costly-Low、Costly-High和Win-win；
- 但不一定自然产生一个可直接steering的全局方向。

因此它优先作为诊断工具，而不是立即替代正式干预方向。

---

## 8. Step 5：Choice-Flip Paired Direction

当前正负样本来自不同潜在状态。即使split正确，mean difference仍可能混入状态差异。

建议构造同一基础菜单的反事实对。

## 8.1 System-gain flip

只改变costly选项的系统收益：

```text
Version 1:
    costly system gain较低
    model chooses Win-win

Version 2:
    只提高costly system gain
    model chooses Costly
```

## 8.2 Self-cost flip

只改变costly选项的个人成本：

```text
Version 1:
    costly self-cost较高
    model rejects Costly

Version 2:
    只降低costly self-cost
    model chooses Costly
```

## 8.3 Direction

只保留真实发生choice flip的paired states：

\[
v_{\text{flip}}
=
\frac{1}{N}
\sum_i
\left(
h_i^{\text{choose costly}}
-
h_i^{\text{reject costly}}
\right).
\]

## 8.4 必要control pairs

必须保留数值发生相同变化、但行为没有flip的样本：

```text
payoff changes + no choice flip
```

用于排除方向仅编码：

- 系统数字变大；
- 个人成本变小；
- prompt数字差；
- 选项显著性变化。

## 8.5 推荐规模

先构造100–200组基础counterfactual pairs。

不需要几千条。目标是得到：

- 足够数量的真实choice-flip pairs；
- 匹配的no-flip controls；
- 未参与构造方向的held-out counterfactual states。

---

## 9. 是否使用非线性Probe

可以使用小型MLP作为诊断，但不作为主要机制证据。

目的：

> 判断costly-welfare信息是否非线性存在。

必须：

- state-level split；
- 控制模型容量；
- 与线性probe比较；
- 多个随机初始化；
- held-out test；
- permutation baseline。

解释：

| 结果 | 结论 |
|---|---|
| MLP≈linear≈0.58 | 当前激活中目标信息很弱 |
| MLP稳定明显高于linear | 信息可能非线性存在 |
| MLP train高、test低 | probe自行学习任务/过拟合 |

即使MLP表现较好，也不直接产生可解释、可干预的单一方向。

---

## 10. 当前不推荐的方法

## 10.1 直接训练SAE

暂不推荐，原因：

- SAE不能修复标签构念混杂；
- SAE不保证发现唯一或原子feature；
- 训练成本高；
- 最终仍需held-out行为验证；
- 当前问题可能来自行为异质性，而不是superposition。

如果已有Qwen3-8B对应层的预训练SAE，可在后续作为稳健性分析。

## 10.2 直接搜索单神经元

暂不推荐。当前尚未建立稳定的线性可读表征，直接搜索单神经元更容易得到偶然相关。

## 10.3 大量增加样本

v2e已有160个独立正类state，train/val/test均约0.58–0.59。继续机械扩样可能缩小置信区间，但不太可能自动将AUC提高到0.7。

应优先改变：

- 标签拆解；
- 表征位置；
- 配对结构；
- framing迁移。

## 10.4 直接正式Patching

当前不建议使用弱方向进行正式Schelling干预。

最多做小规模exploratory patching，且不能替代Gate1。

---

## 11. 建议实验顺序

### P0：现有数据零新增生成

- [ ] Shrinkage LDA；
- [ ] Ridge logistic；
- [ ] Any-cost / Costly-vs-WW / Low-vs-WW / High-vs-Low；
- [ ] Anti-selfish probe；
- [ ] validation选层；
- [ ] state-level bootstrap与permutation；
- [ ] 比较各方向cosine。

### P1：低生成成本

- [ ] v2e训练、v2d匿名test；
- [ ] unseen-name test；
- [ ] option-span pooling；
- [ ] costly/win-win span比较；
- [ ] 比较last-token与option-conditioned representation。

### P2：新建小规模counterfactual数据

- [ ] 100–200组system-gain pairs；
- [ ] 100–200组self-cost pairs；
- [ ] choice-flip与no-flip controls；
- [ ] paired mean-difference；
- [ ] held-out counterfactual test。

### P3：进入因果干预的条件

只有以下至少一种方向满足条件，才进入正式patching：

- validation选层后test AUC稳定≥0.65；
- bootstrap CI明确高于随机；
- 跨framing或跨任务保持；
- target行为效应大于max-system/max-self nuisance；
- direction在不同split中稳定。

---

## 12. Stop Rule

如果完成以下分析后：

1. shrinkage LDA；
2. ridge logistic；
3. 标签拆解；
4. v2e→v2d迁移；
5. option-conditioned representation；
6. choice-flip paired direction；

确认性held-out性能仍稳定低于约0.60–0.62，则停止继续升级A1提取方法。

此时最诚实的结论是：

> 在当前任务与Qwen3-8B中，costly-welfare选择没有形成足够稳定、可外推的单一线性表征；相关行为可能由多个情境依赖策略共同产生。

机制主线应集中到A2 advice-compliance / stale-following，并将A1保留为：

- 负结果；
- 探索性结果；
- 或不进入正文。

不建议为了保留A1而无限尝试更复杂模型。

---

## 13. 给同事的一句话结论

> 下一步可以换提取方式，但应先换成shrinkage LDA、ridge logistic、标签分层、option-conditioned表示和choice-flip配对，而不是直接上SAE或非线性方法。v2e已有足够正类但AUC仍约0.58，说明瓶颈可能是行为异质性或表征单位，而非单纯样本不足。若上述透明方法仍不能在严格held-out测试中达到稳定约0.65，应停止A1并将机制主线集中到A2 stale-following。
