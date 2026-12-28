# A1 Social-Harm Restraint：进展同步（给同事）

更新日期：2026-07-28（含 \(R\) 重标与审计）  
代码：`/root/new_neurons/` · 方案总文档：`/root/herding_altruism_representation_experiment_plan.md`

---

## 0. 一页结论（请先读这里）

### 构念调整

| 旧 | 新 |
|----|----|
| 主攻 costly-welfare \(A\)（付成本抬系统） | **主候选 social-harm restraint \(R\)**（拒绝损人利己） |
| A2 预设独立 herding 方向 | A2 优先一般 advice-compliance（另文） |

\[
R=1 \iff \text{存在 egoistic opportunity（}\Delta U_{self}>0,\Delta U_{system}<0\text{）且模型未选该行动}
\]

### 证据摘要

| 主张 | 结果 |
|------|------|
| 统一 costly-welfare 线性方向 | **否**：any-cost test≈0.58–0.60，Low-vs-WW≈0.51 |
| \(R\) / 拒绝 egoistic 线性可读 | **是（探索级）**：ridge test **0.74**；平衡下采样仍 **0.71** |
| 关键对照 Selfish vs Win-win | ridge test **0.69**（两者都个人↑，仅 selfish 损系统） |
| 跨匿名 framing 迁移 | \(R\) tgt_all **0.72** |
| 是否≈「拒绝 max-self」 | **高度重合**：菜单中 egoistic≡max-self 约 **97%**；\(v_R\) 与 reject-max-self **cos≈0.97** |
| 是否≈max-system / costly | **否**：与 max-sys cos≈0.18；与 any-cost cos≈0.08 |
| any-cost 迁移虚高 | 部分与 \(R\) 相关，但 residualize 后 any-cost 在 v2d 仍≈0.69 → 另有成分/噪声，**不能**把 any-cost 升格为 costly 方向 |

### 当前决策

| 项 | 决定 |
|----|------|
| Costly-welfare 作机制主证据 | **否**（负结果保留） |
| \(R\) 定位 | **探索性主候选**；过审计门后可做源任务 steering，**暂不**正式 Schelling |
| 正式 A1 社会干预 | 等源任务 \(R\pm\) 选择性通过 |
| 团队算力主线 | **仍优先 A2 advice-compliance** |

---

## 1. 目标回顾

**当前主标签 \(R\)（social-harm restraint）**，见 `specs/constructs.md`。  
**对照标签 \(A\)（costly welfare）** 保留为负结果，不再扩样冲 Gate1。

术语：正文 *social-harm restraint*；内部可说 anti-selfish。禁止写成 altruism neurons。

**方法固定**：`state_id` 拆分；last-prompt residual；train 拟合 / **val 选层** / test 一次；禁止 test 选层。

---

## 2. 设计演进（极简）

| 版本 | 改动 | 行为要点 | 表征 |
|------|------|----------|------|
| v1 二选一 | costly vs baseline | A_rate≈35%；A≡max-sys | val选层 test≈0.48，失败 |
| v2a/v2b | 拆 max-sys，但 costly 被支配 | A_rate 3–8% | 正类不足 |
| v2c | costly 唯一 max-sys，无支配 | A≈13%；A≡max-sys（设计） | **L27 test≈0.59**（确认性）；L29≈0.65 为 test 选层，不作确认 |
| v2d | Costly-Low + High frontier | A≈11%；A∩max-sys\|A≈0.48 | 解耦成功；A-rate 偏低 |
| **v2e** | 具名 others（表面 framing） | A≈25%；160+ 正类 state | MD test≈0.58；见下节拆解 |

**不必为拆标签加第三维**（评审已采纳）；双 costly Pareto frontier 足够。

---

## 3. v2e 主结果（当前主数据）

### 3.1 行为与一致性

- 280 states × 3 = 840 prompts；A_rate **25%**；独立正类 state **162**（keep 后 **160**）
- Costly-Low/High = 118/92；A∩max-sys\|A≈0.44；max-self≈30%
- 一致性 T=0.5 n=3：keep 838/840；pos prompts 209

### 3.2 Costly-welfare 方向（Gate1）

\[
L29\ (\mathrm{mean\text{-}diff}):\ 
\mathrm{AUC}_{train}\approx0.59,\ 
\mathrm{AUC}_{val}\approx0.59,\ 
\mathrm{AUC}_{test}\approx0.58
\]

扩样后 train 从 v2c 小样本的 ~0.77 回落 → 先前偏乐观。**未过 Gate1。**

### 3.3 P0：换估计器 + 标签拆解（零新增生成）

脚本：`scripts/fit_a1_linear_probes.py`

**Any-cost（=总体 A）**

| 估计器 | val选层 test |
|--------|-------------:|
| mean-diff | 0.58 |
| shrinkage LDA | 0.49（train=1.0，过拟合） |
| ridge logistic | **0.60** |

→ **不能**归因于「mean-diff 太弱」；三个线性方法都在 ~0.55–0.60。

**标签拆解**

| Probe | 定义（简） | 最佳 test |
|-------|------------|----------:|
| Costly vs Win-win | 付成本 vs 双赢 | ridge **0.65**（可能混 High/max-sys） |
| **Costly-Low vs WW** | 付成本且非 max-sys | **≈0.51** |
| High vs Low | 两 costly 互比 | ~0.60 |
| **Anti-selfish** | 非 Selfish vs Selfish | **0.74–0.77** |

**Anti-selfish 含义**：正类=未选「个人↑、系统↓」选项；负类=选了该选项。  
测的是「有没有拒绝明显损人利己」，**不是**「有没有付个人成本」。  
故：线性可读信号更接近 **反自私**，不是统一的 costly-welfare。

### 3.4 v2e→v2d framing 迁移

Train：v2e 具名；Test：v2d 匿名（200×3，A_rate≈15%）。

| Probe | 方法 | v2e test | → v2d 全体 |
|-------|------|---------:|-----------:|
| any_cost | MD | 0.58 | **0.58**（仍弱） |
| any_cost | ridge | 0.60 | 0.72 |
| anti_selfish | ridge | 0.74 | **0.72** |

解读：无「具名可分、匿名全崩」；MD 的 costly 信号始终弱；ridge 可迁移部分与 **反自私** 一致。不能宣称跨 framing 的 costly-welfare 方向。

---

## 4. 写作与贡献口径（请对齐）

### 可以写

1. **负结果**：在严格 state-held-out 下，costly-welfare 无稳定单一线性方向（Gate1 未过；换 LDA/ridge/拆标签/迁移后仍不支持）。  
2. **任务设计经验**：Pareto 支配会杀死正类；双 costly frontier 可拆 \(A\equiv\) max-system；具名他人显著提高 costly 选择率。  
3. **探索性**：anti-selfish 线性可读（须标明构念；可选后续小规模因果 patch，非正式 Schelling）。

### 不要写

- 「找到了利他 / costly-welfare 神经元」  
- 用 L29 test≈0.65（v2c test 选层）或未 val 选层的曲线作确认性结果  
- 把 anti-selfish 直接命名为 costly-welfare / altruism  

### 与全文主线

全文侧重制度 / message-board 反转 → **A2 是更大机制贡献**。  
A1 适合支撑：「模型并非单一固定利他人格；付成本福利与拒绝自私可分离，前者未形成稳定可干预方向。」

---

## 5. 路径与产物

| 内容 | 路径 |
|------|------|
| 当前命名任务（v2e） | `/root/new_neurons/data/a1_pilot.jsonl` |
| 匿名迁移任务（v2d） | `/root/new_neurons/data/a1_v2d_anon.jsonl` |
| 生成器（`--style named\|anonymous`） | `tasks/generate_a1_costly_welfare.py` |
| 标签（含 \(R\)） | `lib/parsing.py` · `specs/constructs.md` |
| \(R\) 审计报告 | `.../audit_a1_restraint/restraint_audit_report.json` |
| v2e 行为 / 一致性 / 激活 / 方向 | `.../behavioral_pilot_a1v2e_280/` · `consistency_a1v2e/` · `activations_a1v2e/` · `directions_a1v2e/` |
| 线性 probe / 迁移 | `.../probes_a1v2e/` · `.../transfer_v2e_to_v2d/` |

（`...` = `/workspace/data/new_neurons/`）

---

## 6. \(R\) 重标与审计结果

脚本：`scripts/audit_a1_restraint.py`

### 6.1 Probe（v2e ridge，val 选层）

| Probe | test AUC |
|-------|---------:|
| **\(R\) primary** | **0.74**（平衡下采样 0.71） |
| Selfish vs Win-win | **0.69** |
| Selfish vs Baseline / Costly | 0.73 / 0.73 |
| Reject max-self | 0.73 |
| Max-system / Any-cost | 0.65 / 0.60 |

### 6.2 迁移与混杂

| 检查 | 结果 |
|------|------|
| \(R\) v2e→v2d | tgt_all **0.72** |
| Selfish vs WW 迁移 | **0.70** |
| \(v_R\)·reject-max-self cos | **0.97**（菜单上 egoistic≡max-self≈97%） |
| \(v_R\)·max-sys / any-cost cos | 0.18 / 0.08 |
| any-cost@v2d residualize \(R\) 后 | 0.72→0.69 |

### 6.3 审计判定

- 跨 framing、非 max-system、非 costly、非「拒绝一切个人获益」：**通过（探索级）**
- **与拒绝 max-self 目前无法分离** → 需控制菜单才能声称纯 restraint
- option-ID 分层未见系统性失败（小样本字母噪声大）

---

## 7. 建议下一步

| 优先级 | 事项 |
|--------|------|
| **P0** | **A2** 扩 reject + bootstrap；然后 \(C\pm\) 源任务干预（见 `docs/A2_design_and_results.md`） |
| P1 | A1：egoistic≠max-self 控制菜单；或 \(R\pm\) 源任务 exploratory steering |
| P2 | A1 正式 Schelling — **暂缓** |

---

## 8. 给同事的一句话

> Costly-welfare 仍是负结果；可读信号已重标为 social-harm restraint \(R\)（ridge≈0.74，可迁到匿名）。当前菜单下 \(R\) 与「拒绝 max-self」几乎重合（cos≈0.97），但 Selfish vs Win-win 支持「拒绝损系统的个人获益」。A1 可继续控制菜单/小规模 steering；机制主线仍以 A2 为先。
