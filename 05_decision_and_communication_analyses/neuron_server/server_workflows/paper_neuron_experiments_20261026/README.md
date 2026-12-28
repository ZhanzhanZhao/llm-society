# 论文神经元实验代码与结果

本项目包含三部分实验：**Schelling迁移任务中的神经元发现、token-sharing跨任务预测、留言板社会模拟中的激活干预**。此外保存了最新多随机种子社会结果、H=50评估及静态激活干预结果。

## 1. 目录导航

| 目录或文件 | 内容 |
| --- | --- |
| `code/neurons/` | 源任务采样、CETT提取、稀疏分类器训练及社会模拟 |
| `code/cross_task/` | token-sharing上的Lasso回归、随机子集对照和绘图 |
| `checkpoints/qwen3_lr_l1_10.pt` | 论文使用的276神经元集合及分类器参数 |
| `data/source_discovery/` | 源任务行为、prompt/回答和评估settings |
| `external_data/` | 大型特征文件与模型目录的符号链接 |
| `results/transfer/` | 跨任务指标、逐样本预测和图表 |
| `results/social/paper_illustration/` | 论文干预图示对应的社会模拟 |
| `results/social/latest_multiseed/` | 最新多激活强度、多随机种子的社会模拟 |
| `results/social/archived_qwen3_series/` | 早期条件系列、herding轨迹及相关图表 |
| `results/additional/` | H=50预测和静态激活干预 |
| `results/derived/` | 从已有CSV和轨迹计算的结果汇总 |
| `paper_reference/` | 论文相关TeX、图表及说明 |
| `tools/` | 独立运行、绘图和结果汇总入口 |
| `runs/` | 新运行产生的输出 |
| `EXPERIMENT_DATA_INDEX.md` | 相关数据文件及其用途 |

## 2. 神经元发现

主要文件位于`code/neurons/`，流程为：

```text
collect_dataset.py
  → reconstruct_and_regen.py
  → extract_cett.py
  → preprocess.py
  → train.py
```

| 文件 | 作用 |
| --- | --- |
| `collect_dataset.py` | 生成迁移状态，采样模型决策，记录个人与集体收益变化 |
| `reconstruct_and_regen.py` | 重建prompt并保存回答，用于后续token对齐 |
| `extract_cett.py` | 提取回答token对应的FFN神经元CETT特征 |
| `preprocess.py` | 聚合answer/non-answer特征并构造训练标签 |
| `preprocess_thinking.py` | 可选thinking或move span的特征聚合 |
| `train.py` | 训练L1正则化逻辑回归，保存coef、intercept及模型信息 |
| `model_utils.py` | 模型路径、chat template及thinking处理 |
| `prompt_utils.py` | 效用计算、迁移状态和prompt构造 |
| `schelling_generate_settings.py` | 生成独立评估settings |

主checkpoint为`checkpoints/qwen3_lr_l1_10.pt`，包含276个非零神经元，特征空间为36层×12,288维，共442,368维。

## 3. 跨任务预测

目标任务要求模型分配一定比例的tokens。使用源任务选出的神经元索引，在目标训练集拟合Lasso回归器，并与1,000个同样大小的随机神经元集合比较。

| 文件 | 作用 |
| --- | --- |
| `code/neurons/nature/social_token_dataset_stream.py` | 生成token-sharing回答并直接构造CETT特征数据 |
| `code/neurons/nature/social.py` | token-sharing任务生成与采样 |
| `code/neurons/nature/cett_utils.py` | token span识别、CETT提取等辅助函数 |
| `code/cross_task/token_lr_train.py` | 主实验：所选神经元与随机子集的Lasso回归比较 |
| `code/cross_task/token_results_analysis.py` | 分析回归结果 |
| `code/cross_task/plot_sandbox_social.py` | 绘制五指标对照图 |
| `code/cross_task/token_ridge_train.py` | 支持Ridge/Lasso的单模型辅助入口；主比较使用上面的Lasso程序 |

主比较采用20%测试集、seed=1234。迁移的是神经元集合，目标回归权重重新拟合。指标包括R²、Pearson、explained variance、MSE和MAE。

`results/transfer/results.csv`包含1行所选集合结果和1,000行随机集合结果。主集合在五项指标上均优于所有随机集合。逐样本预测保存在`predictions_10_1e-5.csv`。

`results/transfer/figures/sandbox_D_metrics_panel.pdf`与`paper_reference/figures/transfer.pdf`为同一图文件。`results_token_lr_social_200_10_1e-5.csv`是同主集合的另一份结果文件，不作为独立重复。

## 4. 社会模拟与干预

主要实现位于`code/neurons/emergence_of_altruism/`：

| 文件 | 作用 |
| --- | --- |
| `run_pipeline.py` | 展开模型、条件、随机种子和干预强度，执行模拟与报告 |
| `local_qwen_alpha_llm.py` | 注册FFN激活缩放hook，执行本地模型推理 |
| `src/simulation/engine.py` | 顺序行动、留言板、收益计算、轨迹记录与停止条件 |
| `src/prompts.py` | 居民迁移和其他提示词 |
| `src/analysis/visualizer.py` | 社会指标、图表和Summary报告 |
| `src/analysis/llm_judge.py` | 可选的事后理由判定 |
| `config.yaml` | 街区、容量、轮数、工具和停止条件 |
| `agent_initialization/` | 初始居民与位置 |

论文中的激活乘数λ，在历史CLI中使用`--alpha/--alphas`命名：λ=1为未缩放，λ=0将所选激活置零，λ>1放大激活。它与行为拟合参数α、Lasso正则化参数不同。

### 结果文件

- `paper_illustration/Experiments_20260706_045304_prompt_calc/`：8个完整run，对应两种初始化和λ={0,1,2,3}。
- `latest_multiseed/Experiments_20260724_153116_prompt_calc/`：4个完整run，目录未标明seed。
- `latest_multiseed/Experiments_20260725_031512_prompt_calc/`：seed43的4个完整run、seed44的2个完整run和1个部分run。

每个run主要包含：

```text
trajectories/<agent_id>.json   # 个体行动、收益、理由及可见信息
action_counts_with_steps.json # 每轮行动计数
message_boards.json           # 留言板
simulation.log                # 运行日志
simulation_state.json         # 正常结束时的状态与停止原因
```

最新结果共10个完整run、1个部分run；seed44/λ2只记录了两轮完整轨迹和第三轮34个agent，λ3未保存。终态缺失项在汇总中保持空值。

历史字段`PoA`实际为归一化福利U/U*，越接近1越好；`Gpop`是街区人口Gini。`results/derived/`按最后完整轮计算终态，并提供逐轮指标。

## 5. 运行与查看结果

在项目根目录执行，并选择安装了项目依赖的Python：

```bash
export PYTHON_BIN="$(command -v python)"
```

### 使用已有数据重画图与汇总

```bash
bash tools/plot_transfer.sh
"$PYTHON_BIN" tools/summarize_transfer.py --out-dir runs/my_transfer_summary
"$PYTHON_BIN" tools/summarize_social.py --out-dir runs/my_social_summary
```

以上操作读取已有结果，不调用模型。`plot_transfer.sh`输出PNG/PDF；两个summary程序输出CSV和JSON。

### 重跑跨任务Lasso比较

```bash
bash tools/run_transfer.sh
```

默认使用276神经元checkpoint、1,000随机子集和Lasso正则化参数1e-5，输出至新建的`runs/transfer_<timestamp>/`。加载约16.90GB特征，需要足够内存。`LASSO_ALPHA`和`N_RANDOM`可通过环境变量设置。

### 新建社会模拟

```bash
LAMBDAS='0 1 2 3' SEEDS='43 44' bash tools/run_social.sh

# 单轮链路检查：
LAMBDAS='1' SEEDS='43' MAX_STEPS=1 bash tools/run_social.sh
```

配置和输出均放入新建的`runs/social_<timestamp>/`，默认跳过事后LLM judge。模型推理需要相应计算资源。

### 在已有源特征上重训分类器

```bash
mkdir -p runs/source_train_manual
"$PYTHON_BIN" code/neurons/train.py \
  --dataset_pt external_data/dataset_qwen3.pt --C 10 --test_size 0.2 \
  --out_model runs/source_train_manual/qwen3_lr_l1_10.pt
```

`tools/`中的运行入口显式管理数据路径和新输出目录。保留的早期Shell脚本可能仍有绝对路径；使用其他Python入口时，通过CLI指定数据与输出位置。

## 6. 大型数据与依赖

| 链接 | 内容 |
| --- | --- |
| `external_data/dataset_qwen3.pt` | 约3.54GB的源任务聚合CETT特征 |
| `external_data/token_dataset_social_stream_200_qwen3.pt` | 约16.90GB的目标任务特征与标签 |
| `external_data/Qwen3-8B/` | 预训练模型与tokenizer |

这些是外部文件的符号链接。迁移项目时需同步实际数据并重建链接；只复制本项目目录不会包含这些大文件。

已验证的依赖版本：Python3.10.8、torch2.9.1+cu128、transformers5.12.1、numpy1.26.4、scikit-learn1.7.2、pandas2.3.3、matplotlib3.6.3、seaborn0.13.2。社会模拟还使用accelerate、PyYAML及相关LLM调用组件。

`constant.py`用于平台配置，分享项目之前应清除其中的凭据。

## 7. 可复现范围

- Python与Shell语法检查通过，跨任务绘图和结果汇总均已执行验证。
- 归档的源代码、checkpoint和结果文件保留原始内容。
- 完整轮行动计数与轨迹记录一致；未完成run不提供最终指标。
- `paper_reference/`保留已有论文资料；其中已有`intervention.pdf`，不包含`intervention_only.png`。
- stale-following表的相关轨迹与论文记录已保存，独立生成脚本尚未包含在本集合中。
