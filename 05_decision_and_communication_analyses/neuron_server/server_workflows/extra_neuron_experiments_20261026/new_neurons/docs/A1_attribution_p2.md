# A1 P2：MLP Neuron Attribution（social-harm restraint）

更新日期：2026-07-29  
方案：`docs/A1_sparse_neuron_set_plan.md`  
数据：`data/a1_restraint_p1.jsonl`  
脚本：`scripts/run_a1_neuron_attribution.py`  
产物：`/workspace/data/new_neurons/a1_attribution_p2/`

---

## 0. 结论

在 train harm pairs（n=153）上完成 gradient×Δz attribution，并冻结 \(K\in\{16,32,64,128\}\)。

| 检查 | 结果 |
|------|------|
| Bootstrap Top-K 稳定（K=64 inclusion≈0.88） | **通过** |
| Attribution 符号一致性（≈0.70） | **通过** |
| Frame / h-gap 稳定性（归因图 Spearman≈0.52–0.88） | **通过** |
| Held-out mean-\(z\) 预测 \(m\) | **按 K**：K=32 **通过**（ρ≈0.25）；K=16/64/128 未过阈值 |

**Gate A1-1：有条件通过** — 至少一个预注册 K（**K=32**）同时满足稳定定位与 held-out 预测。  
P3 necessity/sufficiency **优先 K=16/32**；K=64/128 仅作扩展对照，不作主结论。

---

## 1. 方法（预注册）

- Neuron：`mlp.down_proj` 输入 \(z=\mathrm{SiLU}(W_g h)\odot W_u h\)（宽 12288，36 层）
- Clean：`harmful_selfish`；Counterfactual：matched `neutral_selfish`
- \(m=\mathrm{logit}(\mathrm{restraint})-\mathrm{logit}(\mathrm{harmful\ action})\)（last prompt token）
- \(A=\partial m/\partial z\cdot(z^{\mathrm{harm}}-z^{\mathrm{neu}})\)
- Score：\(\mathbb{E}[A]-\lambda\mathrm{Var}(A)\)，\(\lambda=0.5\)
- 冻结：bootstrap inclusion（40）优先，score 打平

---

## 2. 冻结集合摘要

| K | mean inclusion | sign consistency | held-out Spearman(mean \(z\), \(m\)) | A1-1 |
|--:|---------------:|-----------------:|------------------------------------:|:----:|
| 16 | 0.83 | 0.73 | 0.03 | 否 |
| **32** | **0.86** | **0.70** | **0.25** | **是** |
| 64 | 0.88 | 0.70 | −0.01 | 否 |
| 128 | 0.91 | 0.73 | −0.08 | 否 |

Top neurons（各 K 共享靠前位置）：L27:2904，L25:5740，L24:6774，L22:2407，L23:12273。

文件：`frozen_neuron_sets.json`

---

## 3. 产物路径

| 文件 | 内容 |
|------|------|
| `protocol.json` | 预注册协议 |
| `pair_attributions_f16.npy` | 每 pair 的 \(A\) |
| `aggregate.npz` | mean/var/score |
| `frozen_neuron_sets.json` | 冻结 \(\mathcal N_K\) |
| `attribution_summary.json` | Gate 与汇总 |
| `heldout_predictor_audit.json` | mean-z / 加权 / Δz 对照 |

---

## 4. 下一步（P3）

对 **K=32（主）** 与 K=16（稀疏对照）：

1. zero / mean ablation → necessity  
2. activation patch（harm↔restraint）→ sufficiency  
3. matched random / magnitude-matched controls  
4. no-externality（neutral_selfish）选择性  

未通过 necessity 的 K 不进入 sufficiency。
