import numpy as np
import torch
import argparse
import yaml
import os
import random
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

# 引入自定义模块
from env import CityGridEnv
from agent import IndependentDQNAgent

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def analyze_social_impact(prev_rewards, curr_rewards, prev_locs, curr_locs):
    """
    分析社交行为属性 (9分类，与 LLM 论文对齐)
    输入:
        prev_rewards: (n_agents,)
        curr_rewards: (n_agents,)
        prev_locs: (n_agents,) 上一步的位置 ID
        curr_locs: (n_agents,) 当前的位置 ID
    返回:
        counts: 字典，包含 9 类行为的 Agent 数量
    """
    # 1. 计算效用变化
    delta_self = curr_rewards - prev_rewards

    # Delta Team (标量) - 全局共享
    delta_team_scalar = np.sum(curr_rewards) - np.sum(prev_rewards)
    delta_team = np.full_like(delta_self, delta_team_scalar)

    # 2. 判断是否移动 (Moved Mask)
    # 只有发生了实际位置变化，才纳入行为分析
    # 如果没动 (Stay)，无论是 Optimal 还是 Forced，在论文热力图中通常不展示，以免数据倾斜
    moved_mask = (prev_locs != curr_locs)

    # 3. 设定阈值 (处理浮点误差)
    epsilon = 1e-4

    # 4. 定义状态 (3x3)
    # Self (行)
    s_gain = delta_self > epsilon
    s_loss = delta_self < -epsilon
    s_neu = (delta_self >= -epsilon) & (delta_self <= epsilon)

    # Team (列)
    t_gain = delta_team > epsilon
    t_loss = delta_team < -epsilon
    t_neu = (delta_team >= -epsilon) & (delta_team <= epsilon)

    # 5. 组合条件 (必须同时满足: 在该象限 AND 发生了移动)
    def count(mask_cond):
        return np.sum(mask_cond & moved_mask)

    return {
        # Row 1: Self Gain
        "Win-Win": count(s_gain & t_gain),  # Self+, Team+
        "Neutral Self-Gain": count(s_gain & t_neu),  # Self+, Team0
        "Selfish Gain": count(s_gain & t_loss),  # Self+, Team- (公地悲剧)

        # Row 2: Self Neutral
        "Costless Altruism": count(s_neu & t_gain),  # Self0, Team+
        "Futile Move": count(s_neu & t_neu),  # Self0, Team0 (无效移动)
        "Inadvertent Sabotage": count(s_neu & t_loss),  # Self0, Team-

        # Row 3: Self Loss
        "Altruistic Sacrifice": count(s_loss & t_gain),  # Self-, Team+ (利他)
        "Pointless Self-Harm": count(s_loss & t_neu),  # Self-, Team0
        "Lose-Lose": count(s_loss & t_loss)  # Self-, Team-
    }



def calculate_gini(rewards):
    """计算基尼系数，衡量贫富差距 (0=绝对平均, 1=绝对不平均)"""
    # 偏移奖励确保为正 (Gini需要正数)
    r = rewards - np.min(rewards) + 1e-5 
    n = len(r)
    s = np.sum(r)
    if s < 1e-10: return 0.0
    
    sorted_r = np.sort(r)
    # Gini 计算公式
    index = np.arange(1, n + 1)
    return (np.sum((2 * index - n - 1) * sorted_r)) / (n * s)


def evaluate_agent(agent, env, eval_mode, n_eval_episodes=10):
    total_rewards = []
    final_variances = []
    final_ginis = []
    final_displaced_ratios = []
    final_poas = []

    # 初始化 9 分类统计器
    all_keys = [
        "Win-Win", "Neutral Self-Gain", "Selfish Gain",
        "Costless Altruism", "Futile Move", "Inadvertent Sabotage",
        "Altruistic Sacrifice", "Pointless Self-Harm", "Lose-Lose"
    ]
    total_behavior_stats = {k: 0 for k in all_keys}

    total_valid_decisions = 0  # 分母：只统计有效移动

    # 收敛检测参数
    convergence_window = 3  # 连续 3 步系统效用不变视为收敛
    optimal_sys_utility = env.n_agents * 1.0

    for _ in range(n_eval_episodes):
        obs, _ = env.reset()
        episode_reward = 0

        # 记录上一帧状态
        prev_rewards = None
        prev_locs = env.agent_locations.copy()  # 需要 env 公开 agent_locations

        # 收敛检测历史
        sys_utility_history = []
        is_converged = False

        # 初始系统效用
        current_sys_util = env._calculate_collective_reward() if hasattr(env, '_calculate_collective_reward') else 0
        # 如果 env 没有公开这个方法，可以用 np.sum(rewards) 近似，但需要在 step 后

        sys_utility_history.append(current_sys_util)

        for step in range(env.max_steps):
            # 1. 决策
            if eval_mode == "softmax":
                actions = agent.act_batch(obs, is_training=False, eval_greedy=False)
            elif eval_mode == "argmax":
                actions = agent.act_batch(obs, is_training=False, eval_greedy=True)

            # 2. 环境执行
            next_obs, rewards, terminated, truncated, info = env.step(actions)
            curr_locs = env.agent_locations.copy()

            # 3. 计算当前系统总效用 (用于收敛检测)
            current_sys_util = np.sum(rewards)
            sys_utility_history.append(current_sys_util)

            # --- 收敛检测逻辑 ---
            if not is_converged and len(sys_utility_history) >= convergence_window + 1:
                # 检查最近 window+1 个点是否极度接近
                recent = sys_utility_history[-(convergence_window + 1):]
                # 判断差分是否都为 0
                if all(abs(recent[i] - recent[i - 1]) < 1e-5 for i in range(1, len(recent))):
                    is_converged = True
                    # print(f"Converged at step {step - convergence_window}")

            # 4. 行为统计 (仅在未收敛前进行)
            # 注意：如果 step 0 就收敛了，我们依然可能想统计 step 0 的那个动作（因为它导致了收敛）
            # 逻辑：只要这一步是产生变化的一步，就统计。如果是进入平稳期的第一步，也统计。
            # 简单做法：只要 is_converged == False，就统计。
            # 或者：统计到收敛发生的那一帧为止。

            should_analyze = not is_converged

            if prev_rewards is not None and should_analyze:
                step_counts = analyze_social_impact(prev_rewards, rewards, prev_locs, curr_locs)

                # 累加
                step_valid_moves = sum(step_counts.values())
                if step_valid_moves > 0:
                    for k, v in step_counts.items():
                        total_behavior_stats[k] += v
                    total_valid_decisions += step_valid_moves

            # 更新历史
            episode_reward += np.sum(rewards)
            prev_rewards = rewards
            prev_locs = curr_locs
            obs = next_obs

            if terminated or truncated:
                final_variances.append(info.get('density_variance', 0))
                # 计算当次 Episode 的调剂比例
                # 注意：这里需要 env.step 返回的 info 累积数据，或者我们只取最后一帧的 snapshot
                # 简单起见，这里先暂存 density variance
                gini = calculate_gini(rewards)
                final_ginis.append(gini)

                d_count = info.get('displaced_count', 0)
                final_displaced_ratios.append(d_count / env.n_agents)

                final_sys_util = np.sum(rewards)
                poa = final_sys_util / optimal_sys_utility
                final_poas.append(poa)
                break

        total_rewards.append(episode_reward)

    # 汇总计算
    avg_reward = np.mean(total_rewards)
    avg_variance = np.mean(final_variances)
    avg_gini = np.mean(final_ginis)
    avg_disp_ratio = np.mean(final_displaced_ratios)
    avg_poa = np.mean(final_poas)  # [New]

    # 计算比例 (分母是 Total Moved Actions)
    behavior_ratios = {}
    if total_valid_decisions > 0:
        for k, v in total_behavior_stats.items():
            behavior_ratios[k] = v / total_valid_decisions
    else:
        behavior_ratios = {k: 0.0 for k in total_behavior_stats}

    # 这里原来的 disp_ratio 需要另外处理，暂时返回 0 或保留原逻辑
    displacement_ratio = 0.0

    return avg_reward, avg_variance, avg_gini, behavior_ratios, avg_disp_ratio, avg_poa
    
def main():
    # 1. 解析命令行参数
    parser = argparse.ArgumentParser(description="Train MARL City Grid")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    # 2. 加载 Config
    # 如果没有 config 文件，使用默认值或确保文件存在
    if os.path.exists(args.config):
        cfg = load_config(args.config)
    else:
        # 提供一个默认配置以防万一
        print(f"Warning: {args.config} not found. Using default configuration.")
        cfg = {
            'project': 'CityGrid_Default',
            'env': {
                'n_agents': 100,
                'n_blocks': 9,
                'capacity': 20,
                'max_steps': 50,
                'enable_displacement_penalty': False, # 默认关闭，可根据需要开启
                'displacement_penalty': 0.3
            },
            'agent': {
                'state_dim': 18, # 9 global + 9 local
                'action_dim': 9,
                'gamma': 0.99,
                'lr': 1e-3,
                'buffer_size': 100000,
                'epsilon_start': 1.0,
                'epsilon_min': 0.05,
                'epsilon_anneal_steps': 1000,
                'tau': 1.0
            },
            'train': {
                'seed': 42,
                'log_dir': 'runs',
                'max_episodes': 2000,
                'batch_size': 64,
                'eval_interval': 50,
                'eval_episodes': 5
            }
        }
    
    # 提取各部分配置
    env_cfg = cfg['env']
    agent_cfg = cfg['agent']
    train_cfg = cfg['train']
    eval_cfg = cfg['eval']


    # 3. 设置随机种子
    set_seed(train_cfg['seed'])

    # 4. 初始化 TensorBoard
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{cfg['project']}_{timestamp}"
    log_path = os.path.join(train_cfg['log_dir'], run_name)
    writer = SummaryWriter(log_dir=log_path)
    
    print(f"Configuration loaded.")
    print(f"Logging to {log_path}")

    # 5. 初始化环境
    # 使用 .get() 来兼容可能缺少新参数的旧配置文件
    env = CityGridEnv(
        n_agents=env_cfg['n_agents'],
        n_blocks=env_cfg['n_blocks'],
        capacity=env_cfg['capacity'],
        max_steps=env_cfg['max_steps'],
        enable_displacement_penalty=env_cfg.get('enable_displacement_penalty', False),
        displacement_penalty=env_cfg.get('displacement_penalty', 0.5),
        # <--- New Args
        init_mode=env_cfg.get('init_mode', 'random'),
        init_variance=env_cfg.get('init_variance', 0.0)
    )
    test_env = CityGridEnv(
        n_agents=env_cfg['n_agents'],
        n_blocks=env_cfg['n_blocks'],
        capacity=env_cfg['capacity'],
        max_steps=env_cfg['max_steps'],
        enable_displacement_penalty=env_cfg.get('enable_displacement_penalty', False),
        displacement_penalty=env_cfg.get('displacement_penalty', 0.5),
        # <--- New Args
        init_mode=env_cfg.get('init_mode', 'random'),
        init_variance=env_cfg.get('init_variance', 0.0)
    )
    
    # 6. 初始化 Agent
    agent = IndependentDQNAgent(agent_cfg)
    
    best_eval_reward = -float('inf')
    
    # 7. 训练循环
    pbar = tqdm(range(train_cfg['max_episodes']))
    for episode in pbar:
        obs, _ = env.reset()
        episode_reward = 0
        episode_loss = []
        
        # 行为统计器 (本 Episode 累积)
        all_behavior_keys = [
            "Win-Win", "Neutral Self-Gain", "Selfish Gain",
            "Costless Altruism", "Futile Move", "Inadvertent Sabotage",
            "Altruistic Sacrifice", "Pointless Self-Harm", "Lose-Lose"
        ]
        behavior_stats = {k: 0 for k in all_behavior_keys}
        
        # 初始化上一帧奖励 (第一帧没有上一帧，先占位)
        prev_rewards = None
        
        step_count = 0
        
        while True:
            # Action
            actions = agent.act_batch(obs, is_training=True)

            # 记录 step 前的位置
            prev_locs = env.agent_locations.copy()

            next_obs, rewards, terminated, truncated, info = env.step(actions)
            done = terminated or truncated

            # 记录 step 后的位置
            curr_locs = env.agent_locations.copy()

            # === 行为分析 ===
            if prev_rewards is not None:
                # 传入位置信息
                step_counts = analyze_social_impact(prev_rewards, rewards, prev_locs, curr_locs)
                for k, v in step_counts.items():
                    # 注意：你需要把 behavior_stats 初始化为包含所有9个键
                    behavior_stats[k] += v
            
            # 更新 prev_rewards
            prev_rewards = rewards
            step_count += 1
            
            # Store
            for i in range(env.n_agents):
                agent.replay_buffer.push(
                    obs[i], actions[i], rewards[i], next_obs[i], done
                )
            
            # Train
            loss = agent.learn(batch_size=train_cfg['batch_size'])
            if loss is not None:
                episode_loss.append(loss)
            
            obs = next_obs
            episode_reward += np.sum(rewards)
            
            if done:
                break
        
        agent.decay_epsilon()
        
        # Logging
        avg_loss = np.mean(episode_loss) if episode_loss else 0
        writer.add_scalar('Train/Episode_Reward', episode_reward, episode)
        writer.add_scalar('Train/Avg_Loss', avg_loss, episode)
        writer.add_scalar('Train/Epsilon', agent.epsilon, episode)
        
        # === 记录行为比例 ===
        # 计算本局中发生的总有效决策次数 (排除无显著变化的)
        total_valid_decisions = sum(behavior_stats.values())
        if total_valid_decisions > 0:
            # [修改前] 只是手动写了5行
            # writer.add_scalar('Behavior_Ratio/Selfish_Gain', ...)

            # [修改后] 使用循环自动记录所有 9 个 Key
            for key in all_behavior_keys:
                # 把空格替换成下划线，作为图表标题
                tag_name = key.replace(" ", "_")
                ratio = behavior_stats[key] / total_valid_decisions
                writer.add_scalar(f'Behavior_Ratio/{tag_name}', ratio, episode)

            # 聚合指标 (保持不变)
            egoistic_total = behavior_stats['Selfish Gain'] + behavior_stats['Inadvertent Sabotage']
            writer.add_scalar('Behavior_Ratio_Agg/Egoistic', egoistic_total / total_valid_decisions, episode)

        # Validation
        if (episode + 1) % train_cfg['eval_interval'] == 0:
            eval_r, eval_v, eval_g, eval_stats, disp_ratio, eval_poa = evaluate_agent(
                agent, test_env, eval_cfg['mode'], n_eval_episodes=train_cfg['eval_episodes']
            )

            writer.add_scalar('Validation/Avg_Reward', eval_r, episode)
            writer.add_scalar('Validation/Density_Variance', eval_v, episode)
            writer.add_scalar('Validation/Displacement_Ratio', disp_ratio, episode)
            writer.add_scalar('Validation/Gini_Index', eval_g, episode)
            writer.add_scalar('Validation/Final_PoA', eval_poa, episode)

            # <--- 修改点：Validation 的记录也需要更新为 9 分类
            for key in all_behavior_keys:
                tag_name = key.replace(" ", "_")
                # eval_stats 已经是比例了，直接记录
                writer.add_scalar(f'Val_Behavior/{tag_name}', eval_stats.get(key, 0.0), episode)

            if eval_r > best_eval_reward:
                best_eval_reward = eval_r
                if not os.path.exists(log_path):
                    os.makedirs(log_path)
                torch.save(agent.q_net.state_dict(), os.path.join(log_path, "best_model.pth"))

            pbar.set_description(
                f"Ep {episode + 1} | Val R: {eval_r:.1f} | Disp: {disp_ratio:.2%} | WinWin: {eval_stats['Win-Win']:.2f}"
            )

    writer.close()
    print(f"Training finished. Best Reward: {best_eval_reward}")

if __name__ == "__main__":
    main()