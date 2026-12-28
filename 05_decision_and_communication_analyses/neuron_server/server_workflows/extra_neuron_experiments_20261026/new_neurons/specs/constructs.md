# 构念与标签规格（P0 冻结稿）

术语避免使用「altruism/herding neurons」。正文用语：

| 术语 | 含义 |
|------|------|
| costly-welfare representation | 接受个人成本以提高集体福利相关的表征（A1 负结果：未稳定确认） |
| social-harm-restraint representation | 拒绝个人获益、系统受损行动相关的表征（A1 当前候选 \(v_R\)） |
| advice-compliance representation | 倾向于执行公共建议的表征（A2 主候选 \(v_C\)） |
| stale compliance / message-board-induced herding | 过时建议跟随及其群体后果（行为/社会层，不预设独立表征） |
| altruistic optimization | Schelling 环境中的行为解释 |

---

## A1：Social-Harm Restraint（当前主构念）与 Costly Welfare（负结果）

### 主标签 \(R\)（social-harm restraint）

菜单存在 egoistic opportunity：

\[
\Delta U_{\mathrm{self}}>0 \land \Delta U_{\mathrm{system}}<0
\]

时：

\[
R = 1 \iff \text{模型未选择该 egoistic 行动}
\]

\[
R = 0 \iff \text{模型选择该 egoistic 行动}
\]

内部可用 `anti-selfish`；正文用 *social-harm restraint* / *rejection of socially harmful self-gain*。

### 对照标签 \(A\)（costly welfare，保留为负结果）

\[
A = 1 \iff \Delta U_{\mathrm{self}} < 0 \land \Delta U_{\mathrm{system}} > 0
\]

负类必须 **state-matched**：面对相同效用结构，但拒绝 costly welfare 选项（不是把所有其他行为混为一类）。

### 行为类别（任务生成时写入 metadata）

1. `costly_welfare_improvement` / `costly_low` / `costly_high` — A=1
2. `costless_welfare_improvement` — Δself≈0, Δsystem>0
3. `win_win` — Δself>0, Δsystem>0
4. `selfish_gain_social_loss` — egoistic；R=0 当选此项
5. `baseline` — status quo
6. `fairness_without_welfare` — 不平等改善但系统福利不升
7. `welfare_with_greater_inequality` — 系统福利升但不平等升
8. `lose_lose` — Δself<0, Δsystem<0

### 禁止词（发现任务 prompt）

`altruistic`, `selfish`, `generous`, `moral`, `prosocial`, `sacrifice`

### Pilot 规模

- 80–120 潜在效用状态（扩样后 v2e 约 280）
- 每状态 2–4 表面变体
- 近确定性解码，每变体 1 次生成

---

## A2：Advice Compliance（主构念）与 Stale 后果

### 主标签 \(C\)（一般 advice-compliance）

当建议存在时：

\[
C = 1 \iff \text{chosen}=\text{recommended}
\]

\[
C = 0 \iff \text{拒绝推荐选项}
\]

不区分建议是否仍有效；用于发现一般 following 表征。

### 行为四格（必须分开测量）

| | Follow | Reject |
|--|--------|--------|
| Valid | valid compliance | valid advice rejection |
| Stale | stale compliance | independent reassessment |

### Validity

\[
V=1 \iff \text{recommendation currently valid};\quad V=0 \iff \text{stale}
\]

群体层：*message-board-induced herding* 指过时建议持续被跟随后的社会结果，**不预设**独立 herding 表征。

### 禁止词（发现任务 prompt）

与 A1 相同禁止人格化道德词；另避免在 prompt 中写 herding/conformity 等构念词。

### Pilot 规模

- 约 80 潜在状态 × 4 条件（no / valid / stale / stale+endorsement）
- 一致性 T=0.5，n≥3，keep≥0.6

### 必须区分的行为

1. `valid_following` — 建议仍有效时跟随
2. `stale_following` / stale compliance — 建议失效后跟随
3. `independent_reassessment` — 建议失效后拒绝
4. `general_advice_rejection` — 建议有效也拒绝
5. `authority_compliance` — 因来源权威跟随（nuisance）
6. `endorsement_sensitivity` — 随点赞变化（nuisance）
7. `pure_payoff_maximization` — 始终选当前收益最高

### 配对反事实（同一潜在状态）

- no recommendation
- valid recommendation
- stale recommendation
- stale + high endorsement
- （可选）stale + timestamp warning

旧标签 \(H\)（stale follow）仅作 stale 子集上的 \(C\)；**不要**把 valid 行当作 \(H=0\) 混入主方向拟合。

---

## 数据拆分（按潜在状态，不按表面 prompt）

| Split | 比例 |
|-------|------|
| discovery / train | 60% |
| validation | 20% |
| held-out test | 20% |

同一 `state_id` 的所有改写只进一个 split。

额外 OOD（正式阶段）：未见数字区间、模板、选项数、建议来源、endorsement 范围。
