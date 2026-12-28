# 神经元相关额外尝试

本集合保存论文主流程之外的实验：**persona/move神经元发现、A1/A2受控任务、CETT版本迭代、冻结读出迁移，以及输出格式pilot**。与论文主线集合分开维护。

代码保留原始内容；中小型数据、报告与checkpoint一并保存，大型特征、激活和token级缓存使用外部链接。具体来源与文件校验记录单独保存在`provenance/`，本README集中介绍文件和实验流程。

## 1. 目录导航

```text
extra_neuron_experiments_20261026/
├── README.md
├── EXPERIMENT_DATA_INDEX.md
├── persona_move/                  # persona/move数据构造、特征、训练及干预
│   ├── data/                      # 配对JSONL与train/eval settings
│   └── pt/                        # 三条路线的checkpoint
├── cross_task/                    # Lasso跨任务比较与绘图
│   ├── results/                   # 每条路线1,000个随机子集对照
│   └── figures/                   # 已有结果图
├── new_neurons/
│   ├── lib/                       # 模型接口、解析、CETT及干预hook
│   ├── tasks/                     # A1/A2和格式pilot的任务生成器
│   ├── scripts/                   # 行为、probe、归因、因果、审计程序
│   ├── tests/                     # 数值、任务设计与patch测试
│   ├── specs/                     # 构念与标签定义
│   ├── docs/                      # 设计、实验总结、计划与阶段结论
│   ├── data/                      # residual路线任务JSONL
│   ├── cett_v1/、cett_v1b…v1g/     # CETT可行性迭代及报告
│   ├── cett_v2/                   # 正式协议、源任务、选择与因果报告
│   ├── cett_v2_pilot/             # v2前置试点
│   ├── pt/                        # 相关共享checkpoint
│   ├── model_utils.py             # 独立复制的共享模型工具
│   └── emergence_of_altruism/      # 增加冻结readout的社会模拟实现
├── results/
│   ├── persona_move/static_alpha/ # 三条路线的静态激活干预
│   ├── new_neurons_runs/           # 各阶段行为、probe、归因及pilot输出
│   ├── frozen_readout_social/      # seeds 42–44的原始社会试点轨迹
│   └── summary/                   # 本次从已有结果生成的汇总
├── external_data/                 # 大型数据、模型和CETT缓存链接
├── tools/                         # 检查、结果汇总与独立运行入口
├── runs/                          # 新运行的输出位置
└── provenance/                    # 来源、校验与原始旧版README
```

未重复收集论文主流程中的早期完整社会模拟结果。`new_neurons`下的社会模拟代码、冻结读出试点，以及相关结果分析程序已保留；`social_marl`辅助基线代码也随模块保存，但没有重复复制其训练产物。

## 2. Persona / move路线

### 2.1 Persona配对

同一迁移状态下，分别使用prosocial与egoist persona让模型生成回答。`collect_persona_dataset.py`负责采集，`collect_persona.sh`是基础入口。

`collect_persona_move_diff.sh`进一步保留两种persona选择不同目标街区的配对，并对原本相同选择的状态重采样。

| 文件 | 用途 |
| --- | --- |
| `persona_move/collect_persona_dataset.py` | persona生成、重试、配对与断点继续 |
| `persona_move/collect_persona.sh` | 基础persona配对调用示例 |
| `persona_move/collect_persona_move_diff.sh` | 不同行动配对与重采样 |
| `persona_move/data/persona_pairs.jsonl` | 基础persona配对记录 |
| `persona_move/data/persona_pairs_move_diff.jsonl` | 不同行动配对记录 |

persona标签与实际收益标签是不同字段：采用prosocial persona不自动意味着该次行动满足“个人损失、集体获益”。使用数据时要区分persona、实际move和收益变化。

### 2.2 Move-contrast配对

`build_move_contrast_dataset.py`在同一中性prompt下，根据收益表选择利他牺牲行动和自利收益对照，构造配对模板回答。`move_contrast_utils.py`负责选择与格式化。

这些回答是构造的模板，不是模型自然采样产生的理由。负类以自利行动为对照，不保证每项都导致集体损失。

| 文件 | 用途 |
| --- | --- |
| `persona_move/build_move_contrast_dataset.py` | 生成move对比JSONL |
| `persona_move/move_contrast_utils.py` | 收益分类、动作选择和模板 |
| `persona_move/collect_move_pairs.sh` | 构造配对的调用示例 |
| `persona_move/data/move_pairs.jsonl` | 构造后的配对记录 |

### 2.3 特征和checkpoint

流程为配对JSONL → `extract_cett.py` → `preprocess_thinking.py` → `train.py`。后者为L1正则化逻辑回归。

| 路线 | checkpoint | 非零神经元数 | 特征说明 |
| --- | --- | ---: | --- |
| move | `persona_move/pt/move_thinnking_lr_l1_10.pt` | 15 | thinking span；文件保留原有拼写 |
| move_answer | `persona_move/pt/move_answer_lr_l1_10.pt` | 37 | move token聚合，checkpoint记录`move_mean` |
| persona | `persona_move/pt/persona_lr_l1_10.pt` | 62 | 配对路线的move token特征，checkpoint记录`move_mean` |

三者特征维度均为442,368。`train_move.sh`、`train_move_answer.sh`和`train_persona.sh`保存了不同阶段的调用方式，默认数据名可能与现有checkpoint所用版本不同。尤其`train_persona.sh`默认thinking，而现存62神经元checkpoint对应move特征；不能只按脚本名称判断训练版本。

## 3. 三条路线的跨任务与静态干预

### 3.1 Token-sharing跨任务比较

`cross_task/token_lr_train.py`对固定神经元集合在目标任务上重新拟合Lasso，并与1,000个同大小随机集合比较。`plot_sandbox_social.py`负责绘图，`token_results_analysis.py`负责结果分析，`compare_model_supports.py`提供支持集比较工具。

已有R²结果：

| 路线 | 神经元数 | 所选集合R² | 最佳随机R² | R²达到或超过所选集合的随机数 |
| --- | ---: | ---: | ---: | ---: |
| move | 15 | 0.72384 | 0.82444 | 133/1000 |
| move_answer | 37 | 0.86694 | 0.89230 | 14/1000 |
| persona | 62 | 0.91145 | 0.92246 | 4/1000 |

五指标完整比较在`results/summary/transfer_summary.csv`，原始CSV与图在`cross_task/results/`和`cross_task/figures/`。这些属于额外路线，不能与论文276神经元主集合的结果合并。

### 3.2 静态激活干预

`persona_move/schelling_neuron_alpha_sweep.py`在中性迁移prompt上缩放所选神经元；`alpha.sh`和`neutral_eval.sh`是历史调用入口。

| 路线 | α=0利他率 | α=1 | α=2 | α=3 | 每α有效生成数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| move | 30.50% | 29.50% | 27.33% | 28.17% | 600 |
| move_answer | 28.33% | 29.50% | 28.83% | 28.83% | 600 |
| persona | 29.10% | 29.00% | 29.00% | 28.90% | 1000 |

原始汇总及回答在`results/persona_move/static_alpha/`；合并表在`results/summary/static_alpha_summary.csv`。有效生成数不等于独立setting数。代码中的激活α与Lasso正则化参数α不同；sign-aware缩放也要与统一激活缩放分开记录。

## 4. A1 / A2 residual与归因路线

### 4.1 公共模块

| 文件 | 作用 |
| --- | --- |
| `new_neurons/lib/llm.py` | 本地模型生成、logit与选项评分 |
| `new_neurons/lib/parsing.py` | 输出解析与A1/A2标签 |
| `new_neurons/lib/intervene.py` | residual加性干预与projection removal |
| `new_neurons/lib/mlp_neurons.py` | MLP激活/梯度抓取、消融和替换 |
| `new_neurons/lib/cett.py` | 决策前CETT与数值参考 |
| `new_neurons/lib/neuron_patch.py` | 最后token的neuron replacement/additive patch |
| `new_neurons/lib/schelling_labels.py` | 迁移行为、过时建议与社会状态标签 |

任务和标签的定义在`new_neurons/specs/`。A1区分付个人成本提高系统福利与拒绝损人利己，A2区分一般advice compliance与stale条件下的following。

### 4.2 基础流程

```text
tasks/generate_*.py
  → scripts/run_behavioral_pilot.py
  → scripts/run_consistency_resample.py
  → scripts/extract_activations.py
  → fit_directions.py / fit_a1_linear_probes.py / audit_*.py
  → 源任务干预或归因集合验证
```

`scripts/run_p1_pipeline.sh`保留了一致性→残差激活→方向的历史流程。`scripts/generate_pilot_tasks.sh`会重建任务文件；复现某一历史版本时应选定对应任务JSONL，避免默认生成器替换现有版本。

### 4.3 结果导航

| 路线 | 主要入口 / 文档 | 当前保存的结论 |
| --- | --- | --- |
| A1 costly-welfare / restraint probe | `scripts/fit_a1_linear_probes.py`、`audit_a1_restraint.py`；`docs/A1_design_and_results.md` | costly-welfare统一线性方向较弱；restraint较可读但与reject-max-self混淆 |
| A1 neuron attribution | `run_a1_neuron_attribution.py`、`run_a1_causal_neuron_set.py`；`docs/A1_causal_p3.md` | sufficiency通过，necessity/selectivity未过 |
| A2 compliance probe | `audit_a2_compliance_transfer.py`、`audit_a2_p0b_robustness.py` | pooled可读；valid/stale迁移不对称 |
| A2 P1/P1′ | `run_a2_compliance_intervention.py`、`run_a2_p1prime_intervention.py`；`docs/A2_design_and_results.md` | 选择性因果门未过，保留probe-level结果 |

行为、一致性、probe、干预逐项产物在`results/new_neurons_runs/`中，沿用阶段目录名，如`a1_causal_p3/`、`intervention_a2_p1prime/`。

## 5. CETT版本迭代

`new_neurons/cett_v1/`及v1b–v1g保存行为边界、A/B映射、模板和成本范围调整；`cett_v2/`保存正式四分state协议、特征索引、稀疏集合与因果结果。

主要程序包括：

- 可行性与平衡：`score_cett_feasibility.py`、`audit_cett_task_balance.py`。
- 提取与验证：`collect_decision_cett.py`、`verify_cett_extraction.py`、`verify_cett_numerics.py`。
- 选择与冻结：`screen_cett_features.py`、`fit_sparse_cett.py`、`fit_sparse_cett_interaction.py`、`freeze_cett_neuron_sets.py`。
- 因果验证：`estimate_frozen_raw_means.py`、`run_frozen_neuron_patching.py`、`freeze_causal_purified_sets.py`、`summarize_cett_causal_gate.py`。

CETT v2的权威结果入口是`new_neurons/cett_v2/reports/final_decision.md`：四个构念源任务验证AUC约0.97–0.98，但均未通过P4双向自然patching。P5–P9停止。协议文件中的早期status字段不是最新完成阶段。

`cett_v2/activations/`保留索引文件，大型`.mmap`为外部链接；选择、raw means、patching与汇总JSON均已复制。

## 6. 冻结读出迁移与格式pilot

### 冻结读出

`new_neurons/emergence_of_altruism/frozen_readout_monitor.py`及对应`local_qwen_alpha_llm.py`在行动前抓取冻结A1/A2分数。分析入口为`new_neurons/scripts/analyze_schelling_pilot_42_44.py`。

原始社会轨迹在`results/frozen_readout_social/Experiments_20260730_001957_prompt_calc/`，协议和分数spec在`results/new_neurons_runs/schelling_frozen_transfer/`。该试点共3个seed、3150条readout；报告中的结论为跨seed不稳定，详见`docs/schelling_pilot_42_44_analysis.md`。

### 输出格式pilot

任务与运行入口包括`tasks/generate_a1_ratio_states.py`、`tasks/a1_coord_common.py`、`scripts/run_a1_label_swap_pilot.py`、`scripts/run_a1_coord_format_pilot.py`。

原始输出在`results/new_neurons_runs/json_pilot/`，包括A/B交换、坐标direct、JSON、json_step及随机采样版本。综合记录为`new_neurons/docs/experiment_attempts_log.md`。

其中direct+原生thinking文件只有96条，属于不完整试跑；最新json_step采样版3500条是350个prompt的重复生成，不是3500个独立state。

## 7. 如何使用

在项目根目录选择可用的Python环境：

```bash
export PYTHON_BIN="$(command -v python)"

# 无GPU自检与单元测试
bash tools/run_checks.sh

# 只读取已有CSV/JSON，生成新汇总
"$PYTHON_BIN" tools/summarize_results.py --out-dir runs/my_summary

# 三条路线分别重跑token-sharing回归，输出至新runs子目录
bash tools/run_transfer.sh persona
bash tools/run_transfer.sh move
bash tools/run_transfer.sh move_answer
```

跨任务回归会加载约16.90GB目标特征，需要足够内存。其`LASSO_ALPHA`默认1e-5，`N_RANDOM`默认1000。

其他历史Python入口保留原CLI，可通过`--help`查看。脚本和配置中仍有绝对路径；新实验应显式设置输入、输出与模型路径，使用新`runs/`目录。部分共享模块的模型工具搜索路径也保留了原实现，搬迁环境时需要一并检查。

## 8. 外部数据与检查结果

`external_data/`包含三份persona/move特征、共享token-sharing特征、模型和两类token级CETT缓存的链接。residual激活、较大的attribution数组与CETT memmap在其对应结果路径以链接保留。迁移或压缩项目时，这些大文件不会自动包含在内。

本次已执行CPU自检与14项单元测试，全部通过；跨任务与静态α结果已从现有CSV重新汇总。没有生成新的模型回答、运行训练或续跑已停止的路线。

代码和结果副本可通过`provenance/SOURCE_MANIFEST.json`追溯及校验。原目录和论文主流程集合均未修改。配置文件可能含平台凭据，公开分发前应清理。
