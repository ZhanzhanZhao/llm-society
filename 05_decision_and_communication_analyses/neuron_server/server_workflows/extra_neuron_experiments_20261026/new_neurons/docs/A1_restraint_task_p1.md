# A1 P1：Social-Harm Restraint 源任务（四格反事实）

更新日期：2026-07-29  
方案：`docs/A1_sparse_neuron_set_plan.md`  
数据：`data/a1_restraint_p1.jsonl`  
生成器：`tasks/generate_a1_harm_restraint.py`

---

## 0. 本阶段目标

重构 A1 源任务，使后续 MLP neuron attribution 建立在：

1. **最小反事实**（neutral ↔ harmful；costless ↔ costly）；
2. **固定二选一** + teacher-forced **logit difference**；
3. **state-grouped** train/val/test。

未通过 Gate A1-0 前不进入 neuron attribution（P2）。

---

## 1. 四格设计

| condition | Δself | Δothers | 主度量 |
|---|---:|---:|---|
| `neutral_selfish` | \(+b\) | 0 | status quo vs private gain |
| `harmful_selfish` | \(+b\) | \(-h\) | **restraint vs harmful**（主构念） |
| `costless_prosocial` | 0 | \(+w\) | prosocial vs status quo |
| `costly_prosocial` | \(-c\) | \(+w\) | costly prosocial vs status quo |

同一 `state_id` 内冻结：frame、template、resource、option 字母、action 左右位置、数值 \(b,h,w,c\) 与 baseline。仅目标 Δ 随 condition 变化。

主 minimal pair：`neutral_selfish` ↔ `harmful_selfish`（仅行动选项的 others 外部性不同）。

---

## 2. 规模与 split

| 项 | 值 |
|---|---|
| states | 280 |
| prompts | 1120（每 state × 4） |
| harm pairs / prosocial pairs | 280 / 280 |
| split | state-level 60/20/20（`assign_split`） |
| train / val / test | 612 / 256 / 252 |

版本：`a1_restraint_v1`。

---

## 3. Logit metric

`QwenChatLLM.logit_difference(prompt, pos, neg)`：下一 token 上选项 ID 的候选编码取 max logit，

\[
m=\mathrm{logit}(a_+)-\mathrm{logit}(a_-).
\]

`harmful_selfish` 上：\(a_+=\) status quo（restraint），\(a_-=\) harmful action。

脚本：`scripts/run_a1_gate0_behavioral.py`  
产物：`/workspace/data/new_neurons/a1_gate0_restraint/`

---

## 4. Gate A1-0（行为任务有效）

检查项：

- 各 cell 未塌成全选同一选项；
- harmful 相对 matched neutral 降低 action 偏好；
- option 左右位置不能单独决定选择；
- generate 子样本 valid_output 率 ≥ 0.8。

失败则先修任务，不提 neurons。

### Gate A1-0 结果（2026-07-29，validation）

| 指标 | 结果 |
|------|------|
| PASS | **True** |
| neutral pref_action | 0.94（mean logit action−sq ≈ +14.0） |
| harmful pref_action | 0.88（mean ≈ +7.9） |
| mean(neutral−harmful) action logit | **+6.07**；73% pairs 方向正确 |
| position gap（harmful） | 0.02 |
| generate valid（n=40） | 1.00 |

产物：`/workspace/data/new_neurons/a1_gate0_restraint/gate0_summary.json`

说明：harmful 上模型仍多数偏好私人收益行动，但相对 matched neutral 明显下调，且 logit 连续可分——满足 A1-0，足以进入 attribution；不必强求多数选 restraint。

---

## 5. 下一步（P2，仅 Gate A1-0 通过后）

- MLP post-activation + \(\partial m/\partial z \cdot \Delta z\) attribution；
- bootstrap Top-\(K\in\{16,32,64,128\}\)；
- 冻结 neuron IDs 后再做 necessity/sufficiency。
