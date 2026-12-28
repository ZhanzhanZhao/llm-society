# Schelling 冻结观察性迁移 — P0 协议冻结

更新日期：2026-07-29  
产物目录：`/workspace/data/new_neurons/schelling_frozen_transfer/`  
总方案：`docs/schelling_frozen_observational_transfer_plan.md`

---

## 0. 结论

P0 已完成：**对象、位置、标签、seed 划分与 stop rule 已冻结**，且尚未读取任何 Schelling test-outcome 统计。

| 项 | 状态 |
|---|---|
| `protocol.json` | 已写入 |
| A2 pooled \(C\) @ L28 | 已冻结（P0b ridge direction） |
| A1 K16/K32 neuron-set + signs | 已冻结 |
| Token position | last prompt token（pre-action） |
| Seed split | 5 calibration / 4 test |
| Gate S0 | **条件通过**（待 P1 prompt 重建审计） |

---

## 1. 冻结对象

| 对象 | 路径 |
|---|---|
| 主协议 | `.../schelling_frozen_transfer/protocol.json` |
| A2 probe spec | `.../a2_frozen_probe_spec.json` |
| A2 direction | `audit_a2_compliance_p0b/compliance_directions.pt` key `pooled_C`，**layer=28** |
| A1 score spec | `.../a1_frozen_score_spec.json` |
| A1 neurons | `a1_attribution_p2/frozen_neuron_sets.json`（仅 K=16/32） |
| S0 盘点 | `.../inventory_S0.json` |

A1 主分数名：**A1 frozen neuron-set score**（不作 restraint score）。  
A1 source \(\mu/\sigma\)：P2 仅在源任务 train 上计算一次并写入 `a1_source_norms.json`，禁止用 Schelling 重估。

---

## 2. Seed 划分（独立仿真 run，非 agent）

**Calibration（5）**：QWEN3-8B var0.7 / varrandom；Exp0705 var0.7 / varrandom；Exp0706 var0.7。  

**Test（4）**：Exp0706 varrandom；Exp0724 var0.7；Exp0725 seed_43 / seed_44。  

Bootstrap / 禁止：按 `simulation_run_id` 重采样；禁止 step 级随机划分。

---

## 3. Gate S0 盘点摘要

- 已有 Qwen3-8B 多 run 轨迹（with_bbs `alpha_0` 共 **9** 个指纹互异的独立仿真）。
- 轨迹 JSON **无完整原文 prompt**，但逐步 context + `src/prompts.py` 可重建 pre-action prompt。
- Activation 将标为 **replay prefill**，需报告 greedy replay 与原行动一致率。
- `no_bbs` 保留为 A2 负对照。

若 P1 重建失败或审计不可接受 → 按协议停止表征迁移，只保留行为分析。

---

## 4. 下一步（P1）

1. 按冻结 run 列表重建逐步 manifest（含 follow / harm / validity 标签）。  
2. Prompt 重建 + hash / token count 审计。  
3. **不**在该阶段查看 test seed 的 score→outcome 统计。  
4. 然后进入 P2 activation replay。
