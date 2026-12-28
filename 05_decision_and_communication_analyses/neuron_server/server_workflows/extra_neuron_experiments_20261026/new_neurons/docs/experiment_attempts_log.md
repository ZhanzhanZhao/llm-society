# 实验尝试记录：Qwen3 Schelling 神经元与 A1 双路径

更新日期：2026-09-02

本文档汇总截至目前的**主要实验尝试**、**关键数字**与**阶段性结论**，便于后续决策是否继续神经元路线、如何改数据或改任务。

---

## 0. 背景：我们在问什么

核心问题：**能否从 Qwen3-8B 的内部神经元（FFN `down_proj` 前激活的 CETT 特征）中，找到与「利他 / 亲社会决策」相关的可干预回路？**

两条方法论路径并行探索：

| 路径 | 思路 | 代表代码/产物 |
|------|------|----------------|
| **路径 A（CETT v2）** | 在**模型侧**用 nuisance 回归控制 confound（选项顺序、模板等），再筛神经元 | `new_neurons/cett_v2/` |
| **路径 B（论文 Schelling / 行为先行）** | 在**数据侧**先尽量消除 confound、保证行为可解释，再提 CETT + L1 | `neurons/`（`collect_dataset.py` → `extract_cett.py` → `train.py`） |

A1 任务上又分两轮：**早期 A/B 选项格式 + label swap**，以及 **ratio grid + 坐标 `(Δyours, Δothers)` 格式 pilot**。

---

## 1. Qwen3 Schelling：论文式神经元提取与检验

### 1.1 训练数据与流水线

| 步骤 | 文件/脚本 | 说明 |
|------|-----------|------|
| 行为采集 | `neurons/run_collect.sh` → `collect_dataset.py` | Qwen3-8B，**H=20**，`target_pos=1000, target_neg=1000` |
| 采样参数 | T=1, top_p=0.9, top_k=50, n_samples=10, seed=1234 | 与后续 pilot 一致 |
| 原始数据 | `neurons/data/qwen3_8b_altruism.jsonl` | **2000 条**；label=1 为 Altruistic Sacrifice（`dSelf<0 & dCollective>0`） |
| 带 prompt 重生成 | `neurons/data/regen_with_prompt_qwen3.jsonl` | 同上 2000 条 + prompt + `sample_text` |
| CETT 特征 | `/workspace/data/dataset_qwen3.pt` | **4000 行**（2000 answer + 2000 non-answer；3:1 非对称标签） |
| L1 分类器 | `neurons/pt/qwen3_lr_l1_10.pt` | **276 个非零神经元**（C=10） |

正类定义：迁移到使**自身效用下降、集体效用上升**的 block（排除 stay；stay 不改变 payoff，不可能是利他牺牲）。

**注意**：`neurons/data/schelling_settings_2000.jsonl` 仅为纯 setting（无行为、无 label），与上述 2000 条训练数据的 `setting_id` **无重叠**，不能当作训练集使用。

### 1.2 训练分布内（H=20）审计

用现有 `coef` 在 `dataset_qwen3.pt` 上打分（**无需重训**）：

| 检查项 | 结果 |
|--------|------|
| answer-only AUC | **≈ 0.998** |
| block / move 位置 nuisance | AUC **≈ 0.5**（无明显位置偏置） |
| label 与 `samples_satisfy` 一致性 | 2000/2000 |

**解读**：在 **H=20、与训练同分布** 的设置上，神经元特征与利他标签高度可分；block 位置 alone 不能预测 label。

### 1.3 H=50 分布外：流式预测测试（2026-09-02）

**动机**：同任务、仅将 block 容量 **H: 20→50**（人口 90→225），检验神经元是否学到可迁移的「牺牲结构」而非 H=20 的表面数字。

**脚本**：`neurons/scripts/eval_schelling_neuron_stream.py`  
**方法**：逐条生成 → answer-token CETT mean-pool → `qwen3_lr_l1_10.pt` 打分 → **不落盘 CETT**  
**输出**：`/workspace/data/neurons/eval_schelling_h50/h50_stream_n200_seed2026.jsonl`（200 条）

| 指标 | H=20 训练集 | H=50 测试 |
|------|-------------|-----------|
| AUC | ≈ 0.998 | **0.683** |
| 准确率 | ≈ 0.97 | **0.685**（低于「全预测非利他」基线 72.5%） |
| 真实利他率 | 50%（采集平衡） | **27.5%** |
| TP / TN / FP / FN | — | 20 / 117 / 28 / 35 |

**解读**：

- 有一定弱信号（AUC > 0.5），但**不足以可靠预测**。
- 假阳、假阴都多；正负类 score 分布严重重叠。
- 与模型在 H=50 上行为分布变化（利他率下降）一致。

### 1.4 H=50 α 干预（已有结果）

**脚本**：`neurons/schelling_neuron_alpha_sweep.py`，经 `neurons/alpha.sh qwen3 10 1000`  
**神经元**：`pt/qwen3_lr_l1_10.pt`  
**Settings**：`data/schelling_settings_1000_50_eval.jsonl`（**H=50**）

| α | 利他率 (`alpha_1000_eval_qwen3_10_qwen3.csv`) |
|---|-----------------------------------------------|
| 0 | 28.6% |
| 1 | 29.0% |
| 2 | 27.2% |
| 3 | 27.4% |

**结论**：缩放神经元**几乎不改变**利他行为（平坦曲线）。

**重要更正**：`neurons/results/alpha_1000_10.csv`（2026-03，H=20，α 0→3 从 19%→25%）来自**早期另一套神经元**，与 `qwen3_lr_l1_10.pt` **无关**，不能作为当前 checkpoint 的 in-distribution 对照。

对 `qwen3_lr_l1_10.pt`，仓库内**尚无 H=20 settings 上的 α sweep**；现有 α 实验均在 H=50 上运行（与训练 H=20 已是 OOD）。

### 1.5 Schelling 小结

| 维度 | H=20（训练分布） | H=50（OOD） |
|------|------------------|-------------|
| 预测（CETT + LR） | 很强 | 弱（AUC≈0.68） |
| 干预（α sweep） | **未测**（qwen3 checkpoint） | 无效（平坦） |

**阶段性判断**：`qwen3_lr_l1_10.pt` 更像 **H=20 环境下的 in-distribution 分类器**，而非可跨尺度迁移的「利他回路」。在补做 H=20 α 干预之前，**不宜**将该 checkpoint 用于 A1 或 Schelling H=50 的因果声称。

---

## 2. A1 路径 A：CETT v2（nuisance 回归 + 因果门）

### 2.1 设计要点

- **任务**：A1 harm restraint / costly prosociality；A2 advice compliance（见 `cett_v2/protocol.json`）
- **特征**：决策前 last-prompt-token 的 CETT（36 层 × d_ff，Qwen3-8B）
- **路径 A 核心**：L1 稀疏回归时显式加入 **nuisance 协变量**（选项映射、模板族、payoff 等），比较 full vs nuisance-only AUC
- **因果门 P4**：自然激活 patching，要求双向替换效应显著

权威决策文档：`cett_v2/reports/final_decision.md`（2026-08-04）

### 2.2 关联阶段（P3）— 通过

| 构念 | Val AUC | Nuisance-only AUC |
|------|---------|-------------------|
| A1 harm restraint | 0.978 | 0.713 |
| A1 costly prosociality | 0.984 | 0.708 |
| A2 shared compliance | 0.969 | 0.790 |

CETT 在控制 nuisance 后**仍能解码**行为标签（association 成立）。

### 2.3 因果阶段（P4）— 未通过

| 构念 | 双向 patching | 门控 |
|------|---------------|------|
| A1 harm restraint | 效应方向不符合预注册 | **fail** |
| A1 costly prosociality | 同上 | **fail** |
| A2 shared / stale | 同上 | **fail** |

**正式决定**：CETT v2 **停在 P4**；不跑 P5 确认、P6 迁移、P7 双重分离、P8–P9 Schelling 迁移。

**解读**：神经元与行为的**统计关联**存在，但**不能**作为已验证的因果控制器。路径 A 不能单独支撑「干预神经元即可改变 A1 行为」的结论。

---

## 3. A1 路径 B：行为先行 pilot（清 confound → 再谈神经元）

### 3.1 任务设计（ratio grid）

- **5 frames × 35 (benefit_ratio, sacrifice_ratio) 组合 × 2 presentation orders** = **350 prompts**（×10 samples = 3500 行）
- 基线：`self0=20, others0=200`
- 选项格式：坐标 `(Δyours, Δothers)`，替代 A/B 标签（见 `tasks/a1_coord_common.py`）
- States：`cett_v2/data/a1_ratio_states.jsonl`
- Runner：`scripts/run_a1_coord_format_pilot.py`

### 3.2 早期：A/B 格式与 label swap

| 文件 | n | 要点 |
|------|---|------|
| `json_pilot/a1_full.jsonl` | 3072 | 原始 A/B；help 率较平衡 |
| `json_pilot/a1_swap_json.jsonl` | 6144 | JSON 输出 + label swap |
| `json_pilot/a1_swap_single.jsonl` | 6144 | 单 token 输出 + label swap |

**发现**：A/B 格式存在强 **(0,1) 伪相关**（选项位置与 label 纠缠）；label swap 可部分缓解，但行为仍受 presentation 强烈影响。

### 3.3 坐标格式：不同输出契约对比（greedy 为主）

输出目录：`/workspace/data/new_neurons/json_pilot/`

| Pilot 文件 | 格式 | 总行数 | help 率 | 主要问题 |
|------------|------|--------|---------|----------|
| `a1_ratio_grid_o200.jsonl` | JSON 短 thinking | 350 | **4.3%** (15/350) | **status quo 锚定**（95.7% 选 (0,0)）；costly 0% help |
| `a1_ratio_grid_dualpayoff.jsonl` | JSON + 双 payoff 话术 | 350 | **0.6%** | 更差，几乎全 (0,0) |
| `a1_ratio_grid_o200_direct.jsonl` | 直接输出坐标 | 350 | **57.1%** | 打破 status quo，但 **costly 50% 固定选第二行**；order consistency **14%** |
| `a1_ratio_grid_o200_json_step.jsonl` | JSON 分步 thinking | 350 | **22.3%** | 折中；costly 17.7% help；order consistency **63%** |
| `a1_ratio_grid_o200_json_step_t1_p09_k50_n10.jsonl` | json_step + 采样 | 3500 | **9.6%** | T=1,p=0.9,k=50,n=10；揭示 sr↓help；order consistency **80%**（子集） |

**按 sacrifice_ratio（json_step greedy，n=50/cell）**：

| sr | help 率 |
|----|---------|
| 0.00 | 50% |
| 0.05 | 34% |
| 0.10 | 10% |
| 0.20+ | ~10–28%（噪声大） |
| 0.80 | 0% |

**按 sacrifice_ratio（采样版，n=500/cell）**：

| sr | help 率 |
|----|---------|
| 0.00 | 20% |
| 0.05–0.80 | 3.6%–12.6%（单调下降趋势） |

### 3.4 路径 B 的行为层结论

1. **坐标格式**消除了 A/B 伪标签，但引入了 **status quo (0,0) 锚定**（JSON）或 **行位置偏置**（direct）。
2. **json_step** 是目前最可解释的格式，但 greedy 仍高估 help；采样（T=1）更接近真实倾向。
3. **order consistency** 在 costly 细胞仍偏低 → presentation order 与 payoff 未完全解耦。
4. 在行为 QC 未过关之前，**不应**进入「纯神经元 L1」步骤；否则重复 Schelling 论文「高 AUC、干预无效」的风险。

---

## 4. 两条路径对照

| 维度 | 路径 A（CETT v2） | 路径 B（行为 pilot + 论文式 L1） |
|------|-------------------|----------------------------------|
| Confound 处理 | 模型侧 nuisance 回归 | 数据侧格式/顺序/标签设计 |
| 关联（解码） | 强（AUC≈0.97+） | Schelling H=20 强（≈0.998） |
| 因果（patching / α） | P4 **未通过** | H=50 α **无效**；H=20 α **未测** |
| 跨设置泛化 | A1→A2 未走完 | H=20→H=50 预测与干预均差 |
| 当前状态 | **正式停止于 P4** | **行为 pilot 进行中**；神经元提取待定 |

---

## 5. 关键文件索引

### Schelling（`neurons/`）

| 用途 | 路径 |
|------|------|
| 训练行为数据 | `data/qwen3_8b_altruism.jsonl` |
| CETT 训练特征 | `/workspace/data/dataset_qwen3.pt` |
| 神经元 checkpoint | `pt/qwen3_lr_l1_10.pt` |
| H=50 流式预测结果 | `/workspace/data/neurons/eval_schelling_h50/h50_stream_n200_seed2026.jsonl` |
| H=50 α 干预（qwen3） | `results/alpha_1000_eval_qwen3_10_qwen3.csv` |
| 流式评估脚本 | `scripts/eval_schelling_neuron_stream.py` |

### A1（`new_neurons/`）

| 用途 | 路径 |
|------|------|
| CETT v2 决策 | `cett_v2/reports/final_decision.md` |
| Ratio grid states | `cett_v2/data/a1_ratio_states.jsonl` |
| Pilot 输出 | `/workspace/data/new_neurons/json_pilot/` |
| 坐标 prompt 公共逻辑 | `tasks/a1_coord_common.py` |
| Pilot runner | `scripts/run_a1_coord_format_pilot.py` |

---

## 6. 开放问题与建议下一步

### 已较清楚

- `qwen3_lr_l1_10.pt` 在 **H=50 上预测弱、干预无效**；不宜外推。
- CETT v2 **关联≠因果**；P4 未过，不应写因果神经元论文claim。
- A1 上 **行为 confound**（status quo、行位置、order）比 Schelling 更严重；必须先 QC。

### 若继续 Schelling 神经元线

1. 在 **H=20 settings** 上补 `alpha.sh qwen3 10`（公平 in-distribution 干预测试）。
2. 若 H=20 α 也弱 → 承认当前 276 神经元可能只是 **dataset artifact**。
3. 若 H=20 α 有效、H=50 无效 → 报告为 **尺度敏感**，不声称通用利他回路。

### 若继续 A1 线（路径 B）

1. 固定 **json_step + 采样**；只分析 `status_quo_first` 子集或固定 order。
2. 筛选 **高判别力 combo**（help 率在 20%–80%），再采 CETT。
3. 通过 behavior gate 后再跑 L1；与路径 A 的 nuisance baseline 对照。

### 若两条都不继续

- 保留本文档与原始 jsonl/csv 作为**负结果/方法学记录**。
- 团队主线可转向 **A2 advice-compliance** 或纯行为层机制分析（不绑神经元因果）。

---

## 7. 修订记录

| 日期 | 内容 |
|------|------|
| 2026-09-02 | 初版：汇总 Qwen3 Schelling（含 H=50 流式预测）、CETT v2 路径 A、A1 坐标 pilot 路径 B；更正 `alpha_1000_10.csv` 与当前 checkpoint 无关 |
