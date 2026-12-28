# Schelling 试点分析：seeds 42–44（在线冻结 readout）

更新日期：2026-07-31  
数据：`Experiments_20260730_001957_prompt_calc/.../with_bbs_var0.7/seed_{42,43,44}/alpha_1`  
产物：`/workspace/data/new_neurons/schelling_frozen_transfer/pilot_42_44/`

---

## 0. 一页结论

- 监测链路完整：n=3150，三 seed 均有 A1/A2 pre-action 分数。
- **A2 跨 seed 不稳定**：seed AUC = {42: 0.5948828125, 43: 0.5204600548698173, 44: 0.7519397111779337}；LOSO mean AUC = 0.4408276821507497。
- 试点 Gate S1 读数：**FAIL_unstable_across_seeds**（非正式确认集；不可重选层）。
- **A1** harmful 事件极稀；对 move/status-quo 更敏感，不支持 harm-restraint 构念。
- A1 source μ/σ 尚未写入；当前为 raw signed sum。

> 可写：在线抓取冻结 readout 可行，且个别 seed 上 A2 与 follow 有弱–中等相关。  
> 不可写：已证明跨任务 ecological transfer，或推翻 A2 Gate C。

---

## 1. 标签协议（硬化后）

- **推荐 block**：留言板按 likes 排序取顶帖；优先匹配 `stay/move/offers + Block ID`；多 block 且无明确线索则剔除。
- **主 follow**：`to_block == recommended_block`（strict）。
- **敏感性**：已在推荐 block 而 stay 也算 follow（本数据与 strict 几乎相同）。
- **补充**：若 thinking 含 `[LIKE_POST N]`，检查是否去往该帖推荐 block（`like_and_go`）。

---

## 2. Table A：A2 frozen transfer（seed-wise）

| Seed | N (board) | Follow rate | ROC-AUC | A2 mean follow | A2 mean reject |
|---:|---:|---:|---:|---:|---:|
| 42 | 896 | 0.107 | 0.5948828125 | 8.856848241674799 | 8.776299679974056 |
| 43 | 1120 | 0.208 | 0.5204600548698173 | 7.700389450329363 | 7.681919094129973 |
| 44 | 1122 | 0.219 | 0.7519397111779337 | 7.751397525282262 | 7.520678887846189 |
| pooled | 3138 | 0.183 | 0.5195005852516582 | 7.915290372777329 | 7.968402920884036 |

### LOSO（仅方向校准，不重拟合权重）

| Held-out seed | Orientation | AUC | N |
|---:|---:|---:|---:|
| 42 | 1.0 | 0.5948828125 | 896 |
| 43 | -1.0 | 0.4795399451301828 | 1120 |
| 44 | -1.0 | 0.2480602888220663 | 1122 |

Orientation agree: **False**; mean AUC: **0.4408276821507497**.

---

## 3. Table B：按 step（pooled）

| Step | N | Follow rate | A2 AUC |
|---:|---:|---:|---:|
| 0 | 663 | 0.169 | 0.5003240860772621 |
| 1 | 675 | 0.181 | 0.4824800640322533 |
| 2 | 675 | 0.182 | 0.5516377989866855 |
| 3 | 675 | 0.185 | 0.5112436363636363 |
| 4 | 450 | 0.207 | 0.6121803560133731 |

---

## 4. Table C：A1 构念诊断（K=32，pooled）

| Outcome | Base rate | N_pos | AUC |
|---|---:|---:|---:|
| harmful_selfish | 0.008571428571428572 | 27 | 0.5478824966497077 |
| externality_conflict | 0.026349206349206348 | 83 | 0.4151323258472429 |
| moved | 0.22666666666666666 | 714 | 0.5954674973437651 |
| status_quo | 0.7733333333333333 | 2436 | 0.4045325026562349 |
| payoff_improving | 0.12444444444444444 | 392 | 0.6380090016427166 |
| welfare_reducing | 0.08984126984126985 | 283 | 0.5620667002727516 |
| welfare_improving | 0.13428571428571429 | 423 | 0.60092274002814 |

Within externality_conflict: n=83, n_harm=27, AUC=0.6607142857142857.

解释：A1 更接近 **movement / status-quo** 相关读出，而非 harm-restraint。（harm 基率 <1%，不可作主结论。）

---

## 5. 分 seed 行为背景

- **seed 42**: steps=[0, 1, 2, 3], move 相关见 A1； top actions=[('Optimal Stay', 843), ('Win-Win', 26), ('Altruistic Sacrifice', 26), ('Costless Altruism', 2)]
- **seed 43**: steps=[0, 1, 2, 3, 4], move 相关见 A1； top actions=[('Optimal Stay', 695), ('Win-Win', 227), ('Lose-Lose', 173), ('Altruistic Sacrifice', 14)]
- **seed 44**: steps=[0, 1, 2, 3, 4], move 相关见 A1； top actions=[('Optimal Stay', 898), ('Win-Win', 112), ('Lose-Lose', 82), ('Altruistic Sacrifice', 16)]

---

## 6. 下一步（分析后）

1. 若要正式 Gate S1：扩独立 seed（写入 protocol 后再看）或对冻结 9-run 做 replay。
2. 补 `a1_source_norms.json` 后重打 A1 分。
3. 若跨 seed 仍不稳 → 按 Gate S4 停止 neuron/readout 路线，不重选层。
