import numpy as np

class CityState:
    def __init__(self, N=1, M=2, H=100, rho0=0.5, m=0.5, init_var=0.0):
        self.N = N
        self.M = M
        self.H = H
        self.m = m
        self.turn = 0
        self.time = 0
        self.total_blocks = N * M
        self.occupied = self._init_city(rho0, init_var)
        self.delta_Us = np.zeros_like(self.occupied, dtype=float)
        self.delta_us = np.zeros_like(self.occupied, dtype=float)


    def _init_city(self, rho0, init_var=0.0):
        """
        初始化城市分布。
        参数：
            rho0: 平均密度（总人数 = N*M*H*rho0）
            init_var: 初始方差比例 (0 表示完全均匀, 0.2 表示20%波动, -1 表示完全随机)
        """
        total_blocks = self.total_blocks

        # 完全随机模式
        if init_var < 0:
            total_population = int(total_blocks * self.H * rho0)
            for _ in range(100):  # 最多尝试100次
                occ = np.zeros(total_blocks, dtype=int)
                idxs = np.random.choice(total_blocks, total_population, replace=True)
                for i in idxs:
                    if occ[i] < self.H:
                        occ[i] += 1
                if np.all(occ > 0):  # ✅ 确保每个block非空
                    return occ
            print("⚠️ Warning: Could not generate non-empty city after 100 tries.")
            return occ  # 若多次尝试仍失败，则返回最后一次结果

        total_target = int(round(total_blocks * self.H * rho0))

        for _ in range(100):  # 最多尝试100次
            # === Step 1: 生成带方差的密度 ===
            if init_var <= 0:
                densities = np.ones(total_blocks) * rho0
            else:
                std = init_var * rho0
                densities = np.random.normal(rho0, std, size=total_blocks)
                densities = np.clip(densities, 0, 1)
                densities *= rho0 / np.mean(densities)
                densities = np.clip(densities, 0, 1)

            # === Step 2: 转换为整数占用人数 ===
            occupied = np.round(densities * self.H).astype(int)
            occupied = np.clip(occupied, 0, self.H)

            # === Step 3: 修正以保持总人数恒定 ===
            diff = total_target - np.sum(occupied)
            if diff != 0:
                idxs = np.random.choice(total_blocks, abs(diff), replace=True)
                if diff > 0:
                    for i in idxs:
                        if occupied[i] < self.H:
                            occupied[i] += 1
                else:
                    for i in idxs:
                        if occupied[i] > 0:
                            occupied[i] -= 1

            if np.all(occupied > 0):  # ✅ 确保没有空街区
                return occupied

        print("⚠️ Warning: Could not generate non-empty city after 100 tries.")
        return occupied  # 返回最后一次生成的结果

    def u(self, rho):
        rho = np.clip(rho, 1e-6, 1 - 1e-6)
        return np.where(rho <= 0.5, 2 * rho, self.m + 2 * (1 - self.m) * (1 - rho))

    def compute_metrics(self, from_idx=None):
        densities = self.occupied / self.H
        u_current = self.u(densities)
        total_U = self.H * np.sum(densities * u_current)

        self.delta_us = np.zeros_like(densities, dtype=float)
        self.delta_Us = np.zeros_like(densities, dtype=float)

        if from_idx is not None:
            u_from = u_current[from_idx]
            for i in range(self.total_blocks):
                if self.occupied[i] < self.H and i != from_idx:
                    rho_new = (self.occupied[i] + 1) / self.H
                    self.delta_us[i] = self.u(rho_new) - u_from

                    tmp_dens = densities.copy()
                    tmp_dens[i] += 1 / self.H
                    tmp_dens[from_idx] -= 1 / self.H
                    utils_tmp = self.u(tmp_dens)
                    new_U = self.H * np.sum(tmp_dens * utils_tmp)
                    self.delta_Us[i] = new_U - total_U

        return densities.tolist(), self.delta_us.tolist(), self.delta_Us.tolist()

    def move(self, from_idx, to_idx):
        if self.occupied[from_idx] > 0 and self.occupied[to_idx] < self.H:
            self.occupied[from_idx] -= 1
            self.occupied[to_idx] += 1
            self.time += 1

    def to_dict(self, from_idx=None):
        densities, self.delta_us, self.delta_Us = self.compute_metrics(from_idx)
        return {
            "N": self.N,
            "M": self.M,
            "occupied": self.occupied.tolist(),
            "densities": densities,
            "delta_us": self.delta_us,
            "delta_Us": self.delta_Us,
            "social_utility": float(self.H * np.sum(np.array(densities) * self.u(np.array(densities)))),
            "turn": self.turn,
            "time": self.time
        }

    def get_random_agent_block(self):
        weights = np.array(self.occupied, dtype=float)
        total = np.sum(weights)
        if total == 0:
            return None
        probs = weights / total
        return int(np.random.choice(len(weights), p=probs))