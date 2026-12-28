# 神经元实验数据索引

下表路径均相对项目根目录。先查看`results/derived/`中的汇总，需要逐项分析时再读取对应原始文件。

## 1. 主实验数据

| 文件或目录 | 内容与用途 |
| --- | --- |
| `checkpoints/qwen3_lr_l1_10.pt` | 276神经元主集合，包含分类器参数及神经元选择信息 |
| `data/source_discovery/qwen3_8b_altruism.jsonl` | 源迁移任务的2000条行为采集记录 |
| `data/source_discovery/regen_with_prompt_qwen3.jsonl` | 源任务prompt与模型回答，用于token对齐和CETT提取 |
| `external_data/dataset_qwen3.pt` | 源任务聚合训练特征，约3.54GB，外部链接 |
| `external_data/token_dataset_social_stream_200_qwen3.pt` | token-sharing目标特征与标签，约16.90GB，外部链接 |
| `results/transfer/results.csv` | 主集合与1000个同大小随机集合的五指标比较 |
| `results/transfer/predictions_10_1e-5.csv` | 测试样本真实值、主集合预测及1000个随机集合预测，约36MB |
| `results/transfer/results_token_lr_social_200_10_1e-5.csv` | 同主集合的另一份结果文件，不计作独立重复 |
| `results/transfer/figures/sandbox_D_metrics_panel.pdf` | 跨任务五指标图，与`paper_reference/figures/transfer.pdf`一致 |
| `results/social/paper_illustration/Experiments_20260706_045304_prompt_calc/` | 论文干预图示对应的8个完整社会模拟run |
| `results/social/latest_multiseed/Experiments_20260724_153116_prompt_calc/` | 最新系列的4个完整run，seed未在目录中标明 |
| `results/social/latest_multiseed/Experiments_20260725_031512_prompt_calc/` | seed43、44的最新社会模拟，包含1个部分run |
| `results/social/archived_qwen3_series/` | 早期条件系列、herding案例、BBS统计和图表 |
| `external_data/Qwen3-8B/` | 模型及tokenizer，外部链接 |

## 2. 汇总文件

| 文件 | 内容 |
| --- | --- |
| `results/derived/transfer_summary.csv` / JSON | 276神经元与1000随机集合的指标、最佳随机值和比较结果 |
| `results/derived/latest_multiseed_summary.csv` / JSON | 11个最新run：10完整、1部分；终态福利、Gini、利他比例及解析回退次数 |
| `results/derived/paper_illustration_summary.csv` / JSON | 8个图示run的最后完整轮指标 |
| `results/derived/*_summary.json` | 社会模拟JSON还包含人口分布、逐轮指标和行动计数 |

最新终态归一化福利U/U*：

| 运行组 | λ=0 | λ=1 | λ=2 | λ=3 |
| --- | ---: | ---: | ---: | ---: |
| 07-24，seed未标明 | 1.0000 | 0.8889 | 0.8866 | 0.9374 |
| seed43 | 0.9161 | 0.8932 | 0.9084 | 1.0000 |
| seed44 | 1.0000 | 0.8889 | 未完成 | 未找到 |

seed44/λ2只有step0、1完整，step2记录34个agent；不把部分状态作为最终结果。社会模拟的独立重复单位是run，单个run内的agent-turn不是独立社会重复。

## 3. 补充评估

| 文件 | 用途 |
| --- | --- |
| `results/additional/h50_stream/h50_stream_n200_seed2026.jsonl` | H=50跨尺度预测，200条结果，AUC约0.6834 |
| `results/additional/static_alpha/alpha_1000_eval_qwen3_10_qwen3.csv` | 主集合H=50静态激活干预汇总 |
| `results/additional/static_alpha/alpha_1000_eval_qwen3_10_answers_qwen3.jsonl` | 同一静态干预的模型回答 |
| `data/source_discovery/schelling_settings_1000_50_eval.jsonl` | H=50静态评估settings |
| `data/source_discovery/schelling_settings_2000.jsonl` | 纯settings，不是2000条训练行为记录 |

## 4. 读取说明

- JSONL按行读取；轨迹JSON中的`migration_history`保存各轮决策。
- 社会模拟`PoA`字段表示U/U*，`Gpop`表示街区人口Gini。
- CSV提供快速汇总，JSON保留详细信息。主结果与历史对照目录分别存放。
- 外部链接需要实际特征文件与模型存在；迁移时应一并同步并更新链接。
- 表内stale-following诊断的相关原始轨迹和论文记录已保存，独立生成该表的脚本尚未包含。
