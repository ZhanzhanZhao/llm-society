# MARL CityGrid: 拥堵博弈下的行为涌现研究

本项目旨在通过多智能体强化学习（MARL），研究在纯粹理性（Self-Interested）的设定下，智能体群体是如何在有限资源的城市网络中进行决策的。重点关注**策略行为的演化**以及**隐式合作（或利他）现象的涌现**。

## 0. 环境安装

```bash
conda create -n social python=3.10
conda activate social
pip install gymnasium numpy torch matplotlib tqdm pyyaml tensorboard
# 运行训练程序
python main.py
```

## 1. 实验环境设置 (Environment Setting)

我们构建了一个简化的城市拥堵博弈环境 (`CityGridEnv`)。

*   **场景**: $N$ 个智能体需要在 $M$ 个街区（Block）中选择栖息地。
*   **资源限制**: 每个街区有最大容量 $C$（Capacity），也就是房子数量，假设每个房子只能住一个人。
*   **拥堵机制 (Congestion Game)**:
    *   **奖励曲线**: 采用**倒U型效用函数**。
        *   **集聚效应**: 低密度时，人数越多越热闹，奖励上升。
        *   **拥堵效应**: 超过特定阈值（如50%）后，人数越多越拥堵，奖励急剧下降。
    *   **调剂机制 (Displacement)**:
        *   当某个街区申请人数 > 容量时，系统随机抽签。
        *   **胜者**: 留在该街区。
        *   **败者**: 被强制“调剂”到其他随机空闲街区，并受到**调剂惩罚**（Displacement Penalty）。

## 2. 算法选择 (Algorithm)

我们采用 **参数共享的独立 DQN (Parameter Sharing Independent DQN, PS-IDQN)**。

*   **独立学习 (Independent)**: 每个智能体主要最大化自身的累积奖励，不显式考虑团队利益（无中心化 Critic）。这模拟了现实中“自私”的个体。
*   **参数共享 (Parameter Sharing)**: 鉴于智能体是同质的（Homogeneous），所有智能体共用同一个神经网络进行训练。这极大地提高了样本效率和训练速度。TODO: 支持异构 agent 训练。
*   **观测空间 (Observation)**: `[全局密度分布 (9维), 自身当前位置 (One-hot 9维)]`。
*   **决策模式**:
    *   **训练**: $\epsilon$-greedy (探索与利用)。epsilon会线性衰减。
    *   **评估**: Deterministic 或者 Argmax (确定性贪婪)，只展示模型认为的最优策略。

## 3. 关键参数说明 (Parameters)

可在 `config.yaml` 中调节以下参数来模拟不同的社会压力：

| 参数类别 | 参数名 | 默认值 | 含义与影响 |
| :--- | :--- | :--- | :--- |
| **Env** | `n_agents` | 100 | 智能体总数。增加此值会加剧整体资源紧张程度。 |
| **Env** | `n_blocks` | 9 | 资源节点数量。 |
| **Env** | `max_steps` | 10 | 一个episode中进行的步骤，可以理解为每一步是一年/一期，仿真总共持续十期，每个agent目标是最大化10步的sum reward。 |
| **Env** | `capacity` | 20 | 单个节点容量。`n_agents / (n_blocks * capacity)` 决定了系统饱和度。 |
| **Env** | `displacement_penalty` | 0.3 | **调剂惩罚**。值越大，Agent 越不敢去热门区域“赌博”，可能促进保守策略。 |
| **Agent** | `epsilon_anneal_steps` | 1000 | 探索衰减步数。决定了 Agent 花多久时间从随机探索转向理性决策。 |
| **Train** | `max_episodes` | 5000 | 训练总回合数。 |
| **Eval** | `mode` | 'softmax'/'argmax' | 选择evaluate的策略模式，有一定影响 |

## 4. 评估指标体系 (Metrics)

我们不关心 Agent 的“内心动机”，只关注其**策略产生的客观结果**。

### A. 基础性能指标
*   **Avg Reward**: 智能体的平均得分。越高说明群体整体状况越好。
*   **Density Variance (密度方差)**: 衡量人群分布的不均匀程度。方差越低，说明分布越均匀（去中心化）。

### B. 社会行为象限 (Social Impact Analysis)
通过分析单步决策中，**个体收益变化 ($\Delta Self$)** 与 **集体收益变化 ($\Delta Team$)** 的关系，将行为分为四类：

1.  **Win-Win (双赢)**: $\Delta Self > 0, \Delta Team > 0$
    *   *含义*: 理想的协调状态。例如：Agent 从拥堵区移动到空闲区，自己舒服了，原区域也不堵了。
2.  **Selfish (利己损人)**: $\Delta Self > 0, \Delta Team < 0$
    *   *含义*: 典型的公地悲剧。例如：Agent 硬挤进本来就不错的区域，自己赚了，但导致该区域过度拥堵，整体收益下降。
3.  **Altruistic (利他/牺牲)**: $\Delta Self < 0, \Delta Team > 0$
    *   *含义*: 在纯理性设定下，这通常是**“被动利他”**。即 Agent 试图抢占资源但失败，被调剂走了。它的离开缓解了拥堵（利集体），但自己受罚（损个人）。
4.  **Lose-Lose (双输)**: $\Delta Self < 0, \Delta Team < 0$
    *   *含义*: 恶性竞争或无效探索。

### C. 竞争强度指标
*   **Displacement Ratio (被调剂比例)**
    *   *公式*: `被调剂人数 / 总人数`
    *   *含义*: 反映了系统的**内卷程度**。如果该比例很高，说明大量 Agent 都在盲目争夺热门资源，导致大量资源浪费在惩罚上。如果比例下降，说明 Agent 学会了妥协和分流。

## 5. 如何运行与调节

1.  **运行训练**:
    ```bash
    python main.py --config config.yaml
    ```
2.  **观察实验**:
启动 TensorBoard: `tensorboard --logdir runs`


