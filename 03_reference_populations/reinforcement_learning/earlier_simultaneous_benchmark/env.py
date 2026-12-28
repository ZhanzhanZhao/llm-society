import gymnasium as gym
import numpy as np
from gymnasium import spaces


class CityGridEnv(gym.Env):
    def __init__(self, n_agents=225, n_blocks=9, capacity=50, max_steps=10,
                 enable_displacement_penalty=False, displacement_penalty=0.5,
                 init_mode='random', init_variance=0.0):
        super(CityGridEnv, self).__init__()

        self.n_agents = n_agents
        self.n_blocks = n_blocks
        self.capacity = capacity
        self.max_steps = max_steps

        # 调剂惩罚参数
        self.enable_displacement_penalty = enable_displacement_penalty
        self.displacement_penalty = displacement_penalty

        # 初始化模式参数
        self.init_mode = init_mode  # 'random' or 'variance'
        self.init_variance = init_variance

        # 验证容量
        assert self.n_blocks * self.capacity >= self.n_agents, \
            "Total capacity must be >= n_agents"

        self.action_space = spaces.Discrete(n_blocks)
        # Obs: 9 global density + 9 local one-hot = 18 dims
        self.observation_space = spaces.Box(low=0, high=float('inf'), shape=(18,), dtype=np.float32)

        self.current_step = 0
        self.agent_locations = np.zeros(self.n_agents, dtype=int)

    def reset(self, seed=None, options=None):
        # 初始化随机数生成器
        super().reset(seed=seed)

        self.current_step = 0

        # === 初始化分布生成逻辑 ===

        initial_density = self.n_agents / (self.n_blocks * self.capacity)
        occupied = np.zeros(self.n_blocks, dtype=int)

        # --- 模式 1: 完全随机 (Random / High Entropy) ---
        if self.init_mode == 'random':
            # 构建所有可用空位
            all_slots = []
            for b in range(self.n_blocks):
                all_slots.extend([b] * self.capacity)

            # 随机抽签 (不放回)，保证不超载且分布随机
            selected_slots = self.np_random.choice(
                all_slots,
                size=self.n_agents,
                replace=False
            )
            self.agent_locations = selected_slots

        # --- 模式 2: 带方差 (Variance / Segregated) ---
        elif self.init_mode == 'variance':
            # 对应 prepare_agents.py 的逻辑
            std = self.init_variance * initial_density

            # 尝试生成合法分布 (最多尝试100次)
            for _ in range(100):
                # 1. 生成正态分布密度
                densities = self.np_random.normal(initial_density, std, size=self.n_blocks)
                densities = np.clip(densities, 0, 1)

                # 修正均值以匹配总人数期望
                if np.mean(densities) > 0:
                    densities *= initial_density / np.mean(densities)
                densities = np.clip(densities, 0, 1)

                # 2. 转整数并截断
                occ = np.round(densities * self.capacity).astype(int)
                occ = np.clip(occ, 0, self.capacity)

                # 3. 修正总人数 (Fill/Drain)
                current_sum = np.sum(occ)
                diff = self.n_agents - current_sum

                if diff != 0:
                    # 随机选择街区进行增减
                    idxs = self.np_random.choice(self.n_blocks, abs(diff), replace=True)
                    if diff > 0:  # 人少了，加人
                        for i in idxs:
                            if occ[i] < self.capacity: occ[i] += 1
                    else:  # 人多了，减人
                        for i in idxs:
                            if occ[i] > 0: occ[i] -= 1

                # 再次检查总数是否对齐（因为上面的循环可能因为边界条件没补进去）
                if np.sum(occ) == self.n_agents:
                    occupied = occ
                    break
            else:
                # 失败回退策略: 均匀分布
                print("Warning: Variance init failed, fallback to uniform.")
                base = self.n_agents // self.n_blocks
                rem = self.n_agents % self.n_blocks
                occupied = np.array([base] * self.n_blocks)
                occupied[:rem] += 1

            # 将 occ 数组展开为 agent_locations
            residences = []
            for block_id, count in enumerate(occupied):
                residences.extend([block_id] * count)

            self.agent_locations = np.array(residences)
            self.np_random.shuffle(self.agent_locations)  # 打乱 Agent ID 顺序，避免 ID 与位置强相关

        return self._get_obs(), {}

    def step(self, actions):
        """
        actions: (n_agents,) array, 意向目标街区
        """
        actions = np.array(actions)
        self.current_step += 1

        # 1. 解析冲突，获取实际位置
        actual_locations = self._resolve_conflicts(actions)

        # 更新位置
        self.agent_locations = actual_locations

        # 2. 基于实际位置计算密度和基础奖励
        global_density = self._calculate_density()
        block_utilities = self._calculate_utility_curve(global_density)
        rewards = block_utilities[self.agent_locations]

        # === 应用调剂惩罚 ===
        if self.enable_displacement_penalty:
            # 判断哪些 Agent 的意向动作与实际位置不符
            displaced_mask = (actions != actual_locations)
            # 对被调剂的 Agent 扣除分数
            rewards[displaced_mask] -= self.displacement_penalty

        # 生成观测
        observations = self._get_obs(global_density)

        terminated = self.current_step >= self.max_steps
        truncated = False

        # 记录被调剂的人数
        n_displaced = np.sum(actions != actual_locations)

        info = {
            "density_variance": np.var(global_density),
            "displaced_count": n_displaced,
            "mean_reward": np.mean(rewards)
        }

        return observations, rewards, terminated, truncated, info

    def _resolve_conflicts(self, intended_actions):
        """
        处理多个 Agent 想要进入同一个街区的情况
        如果申请人数 > 容量，随机抽签，输者被调剂到其他有空位的街区
        """
        actual_locations = intended_actions.copy()
        applicants = {b: [] for b in range(self.n_blocks)}
        for agent_id, target_block in enumerate(intended_actions):
            applicants[target_block].append(agent_id)

        displaced_agents = []
        open_slots = []

        # 第一轮：确定哪些人留下了，哪些人被踢出了，哪些街区还有空位
        for b in range(self.n_blocks):
            block_applicants = applicants[b]
            n_applicants = len(block_applicants)

            if n_applicants > self.capacity:
                # 超过容量，抽签
                block_applicants = np.array(block_applicants)
                self.np_random.shuffle(block_applicants)
                # accepted = block_applicants[:self.capacity] #这些人成功了
                rejected = block_applicants[self.capacity:]  # 这些人失败了
                displaced_agents.extend(rejected)
            else:
                # 没满，统计空位
                n_free = self.capacity - n_applicants
                open_slots.extend([b] * n_free)

        # 第二轮：将被踢出的人随机分配到空位
        if len(displaced_agents) > 0:
            open_slots = np.array(open_slots)
            # 打乱空位顺序
            self.np_random.shuffle(open_slots)

            for i, agent_id in enumerate(displaced_agents):
                if i < len(open_slots):
                    new_block = open_slots[i]
                    actual_locations[agent_id] = new_block
                else:
                    # 理论上不应该发生（总人数 <= 总容量），除非逻辑有误
                    pass

        return actual_locations.astype(int)

    def _calculate_density(self):
        """计算每个街区的当前密度 (0~1)"""
        counts = np.bincount(self.agent_locations, minlength=self.n_blocks)
        return counts / self.capacity

    def _calculate_utility_curve(self, density):
        """
        倒U型效用函数:
        <= 0.5: reward = 2 * density
        > 0.5:  reward = 1.5 - density (下降更快)
        """
        rewards = np.zeros_like(density)
        mask_up = density <= 0.5
        rewards[mask_up] = 2.0 * density[mask_up]
        mask_down = density > 0.5
        rewards[mask_down] = 1.5 - density[mask_down]  # 你的论文里公式是 1.5 - rho
        return rewards

    def _get_obs(self, global_density=None):
        """
        Observation: [Global Densities (9), Agent Location One-Hot (9)]
        """
        if global_density is None:
            global_density = self._calculate_density()

        # One-hot encoding of location
        one_hot_locs = np.zeros((self.n_agents, self.n_blocks), dtype=np.float32)
        one_hot_locs[np.arange(self.n_agents), self.agent_locations] = 1.0

        # Expand global density to match (N, 9)
        global_density_expanded = np.tile(global_density, (self.n_agents, 1))

        # Concat -> (N, 18)
        obs = np.concatenate([global_density_expanded, one_hot_locs], axis=1)
        return obs.astype(np.float32)