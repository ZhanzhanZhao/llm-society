# A1 P3：Neuron-set 因果验证（Necessity / Sufficiency / Selectivity）

更新日期：2026-07-29  
冻结集：`a1_attribution_p2/frozen_neuron_sets.json`  
脚本：`scripts/run_a1_causal_neuron_set.py`  
产物：`/workspace/data/new_neurons/a1_causal_p3/`  
评估：validation harm pairs（n=64）

---

## 0. 结论

| Gate | 问题 | K=16 | K=32（主） |
|------|------|:----:|:---------:|
| **A1-2 Necessity** | zero/mean ablation 是否降低 restraint \(m\)，且强于 random | **FAIL** | **FAIL** |
| **A1-3 Sufficiency** | 自然 activation patch 是否双向改变偏好 | **PASS** | **PASS** |
| **A1-4 Selectivity** | 效应是否主要在 harmful，而非 neutral | **FAIL** | **FAIL** |

**决策：`proceed_to_schelling_micro = false`。**  
不进入 Schelling。当前稀疏集对 **activation replacement** 敏感，但 **不是**「抑制 harmful-selfish 所必要、且选择性地」的 harm-restraint circuit。

---

## 1. 主结果（K=32）

baseline \(m\)（harmful）mean ≈ **−7.88**（模型强烈偏好 harmful action）。

| 干预 | mean Δ | frac 方向 | 解读 |
|------|--------:|----------:|------|
| zero ablation | **+0.88** | 44% ↓m | 去掉神经元后 restraint **上升**（与 necessity 预测相反） |
| mean ablation | **+1.84** | 12% ↓m | 同上，更强 |
| random zero（5 组池化） | +0.04 | — | 几乎无效应 → 集合非随机噪声 |
| patch neu→harm | **−2.77** | 75% ↓m | 换成 neutral 激活 → restraint 降 |
| patch harm→neu | **+2.44** | 75% ↑sq | 把 harm 激活打到 neutral → 更偏 status quo |
| zero on neutral | **+3.06** | — | 对无外部性任务影响更大 → 选择性失败 |

Generate valid：baseline / zero 均为 1.0（格式未崩）。

K=16 定性相同（zero Δm≈+0.33；patch 双向仍成立）。

---

## 2. 如何理解「可读归因 ≠ necessity」

Attribution 选出的神经元在 **跨条件激活替换** 下确实移动 \(m\)（A1-3），说明它们参与 harmful vs neutral 的表征差异。

但 **zero ablation 平均提高 \(m\)**，不符合「该集合支持 restraint」的 necessity 叙事；更像：

- 集合混有抑制与促进自私行动的单元；或
- 归因符号与因果符号不完全一致；或
- 主要编码 harm/冲突特征，而非 restraint 本身。

因此不能把 \(\mathcal N_{32}\) 写成 social-harm-restraint causal set。

---

## 3. 对项目路线的含义

按 `A1_sparse_neuron_set_plan.md` stop rule：

- **停止**对当前冻结集做 Schelling 迁移；
- **不**为过 Gate 而扩大扫 K / 扫层；
- 可选低成本后续（非必须）：
  1. 只保留 attribution 符号稳定且 ablation Δm<0 的子集再测；
  2. 或接受 A1 停留在 **probe + patching sensitivity** 证据，论文不主张 neuron→society 链。

推荐默认：**收束 A1 因果 neuron 主线**，与 A2 一样明确方法边界；社会动力学故事不依赖本集合。

---

## 4. 产物

| 文件 | 内容 |
|------|------|
| `causal_summary.json` | Gate 判定与汇总 |
| `per_pair_K16.jsonl` / `per_pair_K32.jsonl` | 逐 pair Δ |
| `run.log` | 运行日志 |
