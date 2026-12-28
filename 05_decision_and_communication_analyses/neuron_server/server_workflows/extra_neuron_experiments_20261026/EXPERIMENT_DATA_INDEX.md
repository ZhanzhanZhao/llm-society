# 额外尝试：数据与结果索引

以下路径均相对项目根目录。

## 1. Persona / move

| 路径 | 内容 |
| --- | --- |
| `persona_move/data/persona_pairs.jsonl` | prosocial/egoist配对回答 |
| `persona_move/data/persona_pairs_move_diff.jsonl` | 两种persona产生不同move的配对 |
| `persona_move/data/move_pairs.jsonl` | 按收益表构造的模板move对比 |
| `persona_move/data/schelling_settings_1000_50.jsonl` | 配对构造用train settings |
| `persona_move/data/schelling_settings_1000_50_eval.jsonl` | 独立eval settings |
| `persona_move/pt/move_thinnking_lr_l1_10.pt` | 15神经元集合 |
| `persona_move/pt/move_answer_lr_l1_10.pt` | 37神经元集合 |
| `persona_move/pt/persona_lr_l1_10.pt` | 62神经元集合 |
| `cross_task/results/move_social_200_10_1e-5.csv` | move的1000随机子集对照 |
| `cross_task/results/move_answer_1e-5.csv` | move_answer的1000随机子集对照 |
| `cross_task/results/persona_1e-5.csv` | persona的1000随机子集对照 |
| `cross_task/figures/` | 三条路线已有图表 |
| `results/persona_move/static_alpha/` | 三条路线的静态α汇总与回答JSONL |

大型数据链接：

| 路径 | 文件大小 / 用途 |
| --- | --- |
| `external_data/dataset_move_thinking_qwen3.pt` | 约3.54GB，move thinking特征 |
| `external_data/dataset_move_answer_qwen3.pt` | 约3.54GB，move answer特征 |
| `external_data/dataset_persona_move_answer_qwen3.pt` | 约1.95GB，persona move特征 |
| `external_data/token_dataset_social_stream_200_qwen3.pt` | 约16.90GB，共享目标任务特征 |
| `external_data/cett_move_qwen3/` | token级move CETT缓存目录 |
| `external_data/cett_persona_move_diff_qwen3/` | token级persona CETT缓存目录 |
| `external_data/Qwen3-8B/` | 模型与tokenizer |

## 2. A1/A2与CETT

| 路径 | 内容 |
| --- | --- |
| `new_neurons/data/` | residual路线A1/A2任务与版本数据 |
| `new_neurons/specs/` | 标签、构念与数据划分定义 |
| `new_neurons/docs/` | 实验设计、阶段结果与后续计划 |
| `new_neurons/docs/reference_plans/` | 补充设计资料 |
| `new_neurons/cett_v1*/` | 各版边界试点、协议和审计 |
| `new_neurons/cett_v2/data/` | 正式源任务、split manifest、ratio grid |
| `new_neurons/cett_v2/selection/` | 稀疏模型、稳定性筛选、冻结集合和raw means |
| `new_neurons/cett_v2/causal/` | 双向patching、符号净化及逐项因果结果 |
| `new_neurons/cett_v2/reports/` | extraction_report、causal_report、final_decision |
| `new_neurons/cett_v2/activations/` | 特征/样本索引和外部memmap链接 |

## 3. 逐阶段输出

| `results/new_neurons_runs/`下的目录 | 内容 |
| --- | --- |
| `behavioral_*`、`consistency*` | 模型行为、一致性筛选和统计 |
| `activations*` | residual激活；大型.pt使用外部链接 |
| `directions*`、`probes_a1v2e/` | 方向、probe参数与报告 |
| `audit_a1_restraint/` | A1构念与混淆审计 |
| `audit_a2_compliance*`、`audit_a2_p0b/` | A2迁移与扩reject稳健性 |
| `a1_gate0_restraint/` | 四格任务可行性结果 |
| `a1_attribution_p2/` | 归因、冻结集合、bootstrap与held-out审计 |
| `a1_causal_p3/` | 必要性、充分性、选择性及逐pair结果 |
| `intervention_a2_p1*` | A2方向干预与补救结果 |
| `json_pilot/` | label swap、坐标与JSON输出格式试跑 |
| `schelling_frozen_transfer/` | 冻结spec、协议及3-seed分析 |

原始社会试点另放在`results/frozen_readout_social/Experiments_20260730_001957_prompt_calc/`，含完整个体轨迹、冻结readout和运行记录。

## 4. 建议先看的汇总

- `results/summary/transfer_summary.csv`：三条额外路线的五指标和随机基线比较。
- `results/summary/static_alpha_summary.csv`：三条额外路线的静态α结果。
- `results/summary/route_status.json`：CETT v2、A1因果集合、A2方向和冻结迁移的阶段状态。
- `new_neurons/docs/experiment_attempts_log.md`：较新的跨路线综合记录。
- `new_neurons/cett_v2/reports/final_decision.md`：CETT v2终局判断。

外部链接不等于大文件副本。单独移动此目录前，请先核对所需链接和存储空间；本次未重复复制大型特征或缓存。
