# NHB Society

基于 Concordia 的 LLM 迁移社会实验代码。发布版 **0.6.0 / v6 协议**。每个 agent 新增独立 Goal 组件，要求权衡自己与其他居民的收益；历史协议的执行分支、提示词、配置、实验输出和临时诊断脚本已从交付包移除。

环境状态、选项、收益和指标由程序计算；LLM 负责选择及自报理由。代码不会把不合预期的行动改成最优行动，也不保证模型没有理解错误。

## 1. 默认实验

| 项目 | 设置 |
|---|---|
| 城市 | 9 个街区、225 人、每街区容量 50 |
| 运行长度 | 最多 **10 轮**，每轮每人行动一次 |
| 提前停止 | 连续 3 个完整轮次至少 90% 的人自愿停留；不是 Nash 均衡证明 |
| 调度 | 每轮随机居民顺序，逐人即时执行；每次选项显示重新打乱 |
| 决策 | 候选＋简短意图/理由 → 确认选择；改选时补充最终理由 |
| Goal | 权衡个人与其他居民的收益，由角色/人格影响取舍，不设置固定权重 |
| 记忆 | 自身最近 3 条可见反馈；默认不显示他人迁移史 |
| 模型 | 本地 `qwen3-cuc4`，temperature=0、top_p=1 |
| 接口 | `REPLACE_WITH_API_BASE`；另附 DMX 模型配置 |

“v6”是实验协议标记。本次新增 Goal 会改变模型收到的提示，应作为新条件单独运行，不与旧 v5 结果直接合并。

## 2. 目录

```text
nhb-society/
├── README.md
├── requirements.txt          # 已验证的直接依赖版本
├── pyproject.toml
├── secrets.env.example       # 空密钥模板
├── configs/
│   ├── experiments/          # 5 个完整实验配置
│   └── models/               # 本地 Qwen、DMX 模型参数
├── prompts/shared.txt       # 当前提示模板
├── scripts/
│   ├── setup_user_env.sh     # 在项目内安装环境，不使用 root
│   ├── check.py              # 离线检查，无模型调用
│   ├── run_research.py       # 唯一实验入口
│   └── analyze_research.py   # 按已提交行动计算指标
├── src/
│   ├── environment/         # 城市、收益、布局、邻接关系
│   ├── observation/         # 可见信息、匿名留言和曝光审计
│   ├── agents/              # Concordia Goal、人格和事实记忆组件
│   ├── llm/                 # API 适配、固定模型身份与密钥读取
│   └── experiments/         # 配置、决策、执行、保存和分析
└── tests/                   # 当前协议的离线回归测试
```

发布包不含实验结果、虚拟环境、缓存、真实密钥或原论文资料。新的实验输出统一写入 `runs/`。

## 3. 安装与 API

需要 Python 3.12 或以上。服务器账号为 `cuc-lcc@127.0.0.1`，建议解压到 `/data/models/nhb-society`。

```bash
cd /data/models/nhb-society
bash scripts/setup_user_env.sh
```

脚本在本目录建立 `.venv` 并安装依赖，无 `sudo`。若 Python 不在默认路径，使用 `PYTHON_BIN=/你的/python3.12路径 bash scripts/setup_user_env.sh`。也可手动安装：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/check.py
```

Windows 下使用 Python 3.12 创建虚拟环境，并将命令中的 `.venv/bin/python` 换为 `.venv\Scripts\python.exe`。

配置密钥：

```bash
mkdir -p secrets
cp secrets.env.example secrets/local.env
chmod 600 secrets/local.env
# 编辑 secrets/local.env，填入 LOCAL_LLM_API_KEY；使用 DMX 时再填 DMX_API_KEY。
```

也可以直接设置同名环境变量，环境变量优先于密钥文件。不要把真实密钥写进 YAML、README 或发布包。已有 API 地址和模型名在 `configs/models/` 中；配置文件内明确写出的地址/模型名优先于环境变量，防止实验条件被环境意外覆盖。

使用的是 OpenAI 兼容协议和客户端库，并不要求向 OpenAI 官方服务发送请求。当前适配器沿用对 OpenAI/Azure 官方域名的拒绝规则，提供的本地与 DMX 端点可用。

## 4. 运行、恢复与分析

先做离线检查；它使用测试替身，不调用任何 LLM，不需要 API key：

```bash
.venv/bin/python scripts/check.py
```

下面的运行命令会真正调用 API，默认是 225 人、最多 10 轮：

```bash
.venv/bin/python scripts/run_research.py \
  --config configs/experiments/baseline.yaml --output runs/baseline_seed01

.venv/bin/python scripts/analyze_research.py runs/baseline_seed01
```

同一代码、配置、实际模型和输出目录下，可以显式恢复中断：

```bash
.venv/bin/python scripts/run_research.py \
  --config configs/experiments/baseline.yaml --output runs/baseline_seed01 --resume
```

失败会保留原始响应并停止，不会转换成停留。恢复复用已保存的候选与完成阶段；不要用反复恢复筛选满意结果。改动提示、代码、配置或模型后使用新的输出目录。清理版的代码指纹已经变化，**不能直接续跑旧 v5 目录中的实验**；旧运行应使用其原版本和快照恢复。

若只做快速连通测试，复制一个配置，将 `layout` 改为如下小城市，并设置 `max_steps: 1`、`convergence: null`；不要将小城市结果与 225 人结果混合汇总：

```yaml
layout: {kind: fixed, populations: [1, 1, 1, 1], num_blocks: 4, capacity: 8, utility_kind: paper, utility_m: 0.5}
```

## 5. 修改实验条件

| 配置文件 | 用途 |
|---|---|
| `baseline.yaml` | 单模型、完整信息、无留言板 |
| `board.yaml` | 自身及上下左右可见，开启匿名全局留言 |
| `mixed.yaml` | 固定的本地 Qwen / GPT-4.1-mini 混合社会 |
| `role_text.yaml` | 自然语言描述高宜人性，其余维度中等 |
| `role_numeric.yaml` | 数值大五人格示例：宜人性 0.9，其余 0.5 |

复制配置再调整，不要直接覆盖正在运行的条件：

- **信息**：`state_visibility.mode` 为 `all / neighborhood / own`；四个 `fields` 分别控制 density、self、others、collective。未显示不保证无法从其他字段推导。
- **收益**：`layout.utility_kind` 为 `paper / triangular`；`utility_m` 在 [0,1]。原函数为 ρ≤0.5 时 u=2ρ，否则 u=m+2(1−m)(1−ρ)。默认 m=0.5。改变 m 只直接影响高密度区间。
- **人格**：`personality.assignment` 为 `none / shared / by_agent`。`text` 表示自然语言；`big_five` 要有完整五维、每维在 [0,1]；异质人格通过完整 `by_agent` 映射分配。
- **目标**：配置中的 `goal` 是每个 agent 的 Goal 组件内容，与人格和记忆分开。默认要求权衡自己与其他居民的收益；参与直接选择、候选理由、确认、改选解释及留言提示。修改 goal 后用新目录运行。
- **基座混合**：`models` 定义模型配置，`model_assignment.fractions` 支持两个模型并在初始街区内平衡分配。225 人的 50% 对应 113/112 人。身份不随迁移变化。三个以上模型使用完整 `by_agent` 映射。
- **提示与历史**：`prompt_file` 只能指向本项目 `prompts/` 内的文件；复制模板时保留已有占位符。`context_limits.personal_history / migration_history` 控制历史长度。
- **理由流程**：`flows: [direct]` 配 `intent_mode: off`；`flows: [intent_then_choose]` 配 `intent_mode: action_bound`。只支持 `feedback: log_only`；旧式反复认知纠错已移除。
- **轮次**：`max_steps` 只能是 1–10 的整数；`convergence: null` 关闭提前停止，但仍受上限约束。
- **随机性**：`seeds` 分别管理 layout、assignment、order、display、model。接口未启用服务端 seed 时，不能承诺模型文本逐字复现。

预设布局按 9 街区、225 人、容量 50 设计；其他人数或容量请用 `kind: fixed` 和明确的 `populations`，总人数由人口列表求和。不要只改 `num_blocks` 期待预设布局自动扩展。

### Goal 的默认原文

```text
Weigh your own payoff against the sum of payoffs of all other residents.
Consider both the benefits and costs to yourself and to others when choosing
an action or making a public statement. Use your role or personality to guide
how you balance these interests; no fixed weight is imposed.
Base the tradeoff on the visible facts and acknowledge unknown outcomes.
```

含义是“同时权衡自己的收益与其他所有居民的合计收益，结合角色/人格作出取舍，并承认未知结果”。它不规定 50:50 权重，不强制利他，不替模型计算或选择。全体收益包含个人收益，不能把个人收益与全体收益再相加。实际目标写入 manifest 和行动 observation；Concordia 上下文记录中可检查 `goal` 组件，原始提示可检查 `Decision goal:`。

### 留言板的具体机制

所有居民先依据同一轮初状态发帖，再逐人执行迁移。公开内容为“街区、轮初密度、行动呼吁”；作者和私有理由只保存在后台。帖子只保留当前一轮。

“全局”指全局候选池：默认每个居民最多抽取 12 条他人留言，不是每人读完所有帖子。`board.limit` 必须与 `context_limits.board_messages` 一致；自己的原帖另行提醒。

`board.treatment` 支持：`original` 原声明、`truth_at_send` 将数值声明替换为发送时真值（unknown 不替换）、`no_delivery` 仍生成帖子但不向他人展示。它们与完全关闭留言板是不同条件。

错误数字只记录，不会在 original 条件下自动纠正。格式层仅允许原值不变的数字字符串转换，例如 `"0.125"`→`0.125`。发送时错误、阅读时状态变化、明知所见真值却报告不符分别记录；**不直接把其中任何一项等同于有意欺骗**。

## 6. 结果与人工检查

每次运行保留：

| 文件 / 目录 | 查看内容 |
|---|---|
| `manifest.json` | 完整配置、初态、实际模型、固定模型身份和代码指纹 |
| `snapshot/` | 当时的源码、提示、配置及完整实际依赖版本 |
| `actions/*.json` | 可见选项、真实选项、每次打乱顺序、完整提示/响应、理由、执行前后状态 |
| `messages/*.json` | 密度声明、私有理由、原始响应、发送时知情情况 |
| `board_epochs/*.json` | 同一轮的发帖基准状态 |
| `checkpoint.json` | 已提交行动、当前城市、短记忆、轮次统计 |
| `run_status.json` | 完成/停止原因，是否达到提前停止规则 |
| `metrics.json` | 运行分析命令后生成的指标 |

审查时先看模型当时的可见信息，再核对理由、最终行动、执行结果；未知目的地事后获利不等于事先具有利他意图。`reason_timing: after_revised_choice` 表示改选后的解释，不能当作事前动机。`reason_for_move` 只绑定行动，不能保证理由正确。

API 返回的原文及 reasoning 字段会原样记录；接口没有返回内部 reasoning 时只保留显式理由，并标明缺失，不伪造推理过程。

指标包括 U、U/U*、人均收益、人口/收益 Gini、逐轮轨迹、自己×全体及自己×他人分类、真实/可见机会及条件选择率、利他牺牲、自利收益、分模型成本和收益、留言/曝光、格式与网络质量。U* 用有限人口动态规划计算。

主要行为口径为 **自己×全体**：有代价利他是 Δ自己<0、Δ全体>0；自利获益是 Δ自己>0、Δ全体<0。个人与全体同时下降时，他人仍可能获益；不要混用两套口径。无机会时条件选择率为 null。

有效 α、有意欺骗率和跨种子置信区间没有在本版自动推断。统计重复单位应为独立社会运行。程序正确不保证模型理解正确；正式比较前，应单独检验所用模型对数字、指令和信息边界的理解。

## 7. 清理范围与兼容性

本版移除了旧协议执行分支、旧提示模板和实验配置、旧统计入口、远程临时启动器及依赖历史结果的验收脚本。保留当前决策、留言、身份分配、确定性环境、断点恢复与对应测试，并统一格式及文件命名；新增独立 Goal 组件。

加入 Goal 前，清理版与原 v5 已通过 12 组条件、192 次离线决策的逐项对照，提示、行动、留言及指标一致。加入 Goal 后按新协议重新验证组件传递和回归测试；这一检查不证明模型已经学会正确权衡，也不是新的完整群体实验。

发布前在服务器 Python 3.12.14 环境通过 32 项离线测试，覆盖 Goal 组件及其在决策/留言中的实际传递、10 轮上限、信息遮罩、断点恢复、模型身份分配、收益重算、API 参数和配置完整性。

历史研究目录及其结果作为独立证据保留，不进入发布包。清理不代表重新执行了完整群体实验，也不改变模型能力方面的已知限制。打包后的内容以附带的 `MANIFEST.sha256` 核对；环境、结果和密钥需在使用时单独创建。
