import os
import json
import numpy as np
import yaml
import argparse
import random
from pathlib import Path
import pandas as pd
from src.utils_personality import calculate_big_five_scores


def generate_agents_aligned(num_blocks, block_capacity, initial_density, variance_factor=None):
    """
    完全复刻人类实验的 _init_city 逻辑
    :param num_blocks: 街区数量 (M)
    :param block_capacity: 街区容量 (H)
    :param initial_density: 初始平均密度 (rho0)
    :param variance_factor: 初始方差比例 (init_var). None 表示完全随机模式 (<0)
    :return: List[Dict] Agent列表
    """

    total_target = int(round(num_blocks * block_capacity * initial_density))
    occupied = np.zeros(num_blocks, dtype=int)

    # --- 模式 1: 完全随机 (对应 init_var < 0) ---
    if variance_factor is None:
        print("[Generator] Mode: Random (Balls in Bins)")
        for attempt in range(100):
            # 重置
            occ = np.zeros(num_blocks, dtype=int)
            # 随机选择位置投射 (replace=True 模拟独立事件)
            idxs = np.random.choice(num_blocks, total_target, replace=True)

            # 填充
            for i in idxs:
                if occ[i] < block_capacity:
                    occ[i] += 1

            # 检查是否达标 (人类实验逻辑：确保总人数尽量接近，且非空)
            # 注意：人类代码的随机模式里，如果随机投到了满的格子，人就丢了（if occ[i] < H）。
            # 这会导致总人数 < total_target。
            # 为了严谨，我们这里微调一下：如果没填满，继续填，直到填满总人数。

            current_pop = np.sum(occ)
            while current_pop < total_target:
                idx = np.random.randint(0, num_blocks)
                if occ[idx] < block_capacity:
                    occ[idx] += 1
                    current_pop += 1

            # 约束：每个Block必须有人 (人类实验逻辑)
            if np.all(occ > 0):
                occupied = occ
                break
        else:
            print("⚠️ Warning: Could not generate non-empty city after 100 tries (Random Mode). Using last result.")
            occupied = occ

    # --- 模式 2: 带方差的正态分布 (对应 init_var >= 0) ---
    else:
        print(f"[Generator] Mode: Statistical Variance (Factor={variance_factor})")
        # 对应代码: std = init_var * rho0
        std = variance_factor * initial_density

        for attempt in range(100):
            # Step 1: 生成密度
            if variance_factor <= 0:
                densities = np.ones(num_blocks) * initial_density
            else:
                # 对应代码: densities = np.random.normal(rho0, std, size=total_blocks)
                densities = np.random.normal(initial_density, std, size=num_blocks)

                # 对应代码: densities = np.clip(densities, 0, 1)
                densities = np.clip(densities, 0, 1)

                # 对应代码: densities *= rho0 / np.mean(densities) (修正均值)
                if np.mean(densities) > 0:
                    densities *= initial_density / np.mean(densities)

                # 对应代码: densities = np.clip(densities, 0, 1) (再次截断)
                densities = np.clip(densities, 0, 1)

            # Step 2: 转换为整数
            # 对应代码: occupied = np.round(densities * self.H).astype(int)
            occ = np.round(densities * block_capacity).astype(int)
            # 对应代码: occupied = np.clip(occupied, 0, self.H)
            occ = np.clip(occ, 0, block_capacity)

            # Step 3: 修正总人数 (保持总人数恒定)
            current_sum = np.sum(occ)
            diff = total_target - current_sum

            if diff != 0:
                # 对应代码: idxs = np.random.choice(total_blocks, abs(diff), replace=True)
                idxs = np.random.choice(num_blocks, abs(diff), replace=True)
                if diff > 0:
                    # 需要加人
                    for i in idxs:
                        if occ[i] < block_capacity:
                            occ[i] += 1
                else:
                    # 需要减人
                    for i in idxs:
                        if occ[i] > 0:
                            occ[i] -= 1

            # Step 4: 非空检查
            if np.all(occ > 0):
                occupied = occ
                break
        else:
            print(
                f"⚠️ Warning: Could not generate non-empty city after 100 tries (Var={variance_factor}). Using last result.")
            occupied = occ

    # --- 最终转换: 将统计数字转换为 Agent 列表 ---
    # occupied 是一个数组，例如 [45, 12, 50, ...] 表示每个街区的人数
    residences = []
    for block_id, count in enumerate(occupied):
        residences.extend([str(block_id)] * count)

    # 再次打乱 Agent 列表顺序（不影响街区内的人数，只影响 Agent ID 的分配顺序）
    np.random.shuffle(residences)

    print(f"  -> Generated distribution: {occupied.tolist()}")
    print(f"  -> Total Agents: {len(residences)} (Target: {total_target})")
    print(f"  -> Gini (approx): {_calculate_gini_preview(occupied):.4f}")

    return [{"residence": r} for r in residences]


def generate_agents_from_csv(csv_path):
    """
    从CSV读取真实人类数据。
    逻辑: 不进行任何随机生成，直接读取 agent_id 和 from_idx 作为初始状态。
    """
    print(f"[Generator] Reading Human Data from: {csv_path}")

    # 读取 CSV (不含header处理，默认第一行为header)
    df = pd.read_csv(csv_path)
    agents = []

    for index, row in df.iterrows():
        try:
            # --- 1. 读取位置和ID (CSV最后两列) ---
            # 你的CSV结构: ..., agent_id, from_idx
            raw_agent_id = row.iloc[-2]  # 倒数第二列
            from_idx = int(row.iloc[-1])  # 倒数第一列 (初始街区)

            # --- 2. 读取性别 (CSV第2列, index=1) ---
            raw_sex = row.iloc[1]
            gender = "Male" if ("Male" in str(raw_sex) or "男" in str(raw_sex)) else "Female"

            # --- 3. 读取人格题目 (CSV第3列到第42列, index 2:42) ---
            # 确保切片长度为40
            q_scores_raw = row.iloc[2:42].tolist()
            # 转为float
            q_scores = [float(x) for x in q_scores_raw]

            # 计算分数
            personality_str = calculate_big_five_scores(q_scores)

            # --- 4. 组装数据 ---
            # 注意：这里我们只存储初始信息。
            # 容量(Capacity)和密度(Density)是环境属性，不在Agent身上，由 run_pipeline 的 config 决定。
            agents.append({
                "agent_id": f"R{raw_agent_id}",  # 保持 R+数字 格式
                "residence": str(from_idx),  # 核心：直接使用CSV里的位置
                "gender": gender,
                "personality": personality_str,
                "source_type": "human_csv"
            })

        except Exception as e:
            print(f"[Warning] Error parsing CSV row {index}: {e}")
            continue

    print(f"  -> Successfully loaded {len(agents)} agents.")
    return agents


def _calculate_gini_preview(pops):
    """辅助函数：计算生成的分布的基尼系数"""
    pops = np.sort(pops)
    n = len(pops)
    cum_pops = np.cumsum(pops)
    if cum_pops[-1] == 0: return 0.0
    return (n + 1 - 2 * np.sum(cum_pops) / cum_pops[-1]) / n


def main():
    parser = argparse.ArgumentParser()
    # 这里的 0.1 0.3 对应人类实验代码里的 init_var
    parser.add_argument('--variances', nargs='+', type=float, help='List of variance factors (init_var, e.g., 0.1 0.7)')
    parser.add_argument('--random', action='store_true', help='Generate random distribution (init_var < 0)')
    parser.add_argument('--csv_map', nargs='+', help='Mapping logic: label=path/to/csv')
    args = parser.parse_args()

    if not os.path.exists("config.yaml"):
        print("Error: config.yaml not found.")
        return

    with open("config.yaml", 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # --- Set Global Seed ---
    seed = config['simulation'].get('random_seed', 42)
    print(f"[Init] Setting global random seed to: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    # -----------------------

    num_blocks = config['schelling_model']['num_blocks']
    capacity = config['schelling_model']['block_capacity']
    density = config['schelling_model']['initial_density']

    output_dir = Path("agent_initialization")
    output_dir.mkdir(exist_ok=True)

    # 1. Handle Random (对应人类实验 init_var = -1)
    if args.random:
        fname = output_dir / "citizens_varrandom.json"
        if fname.exists():
            print(f"[Info] Found {fname}, skipping.")
        else:
            print(f"[Generate] Creating {fname} (Mode: Random)...")
            data = generate_agents_aligned(num_blocks, capacity, density, variance_factor=None)
            with open(fname, 'w') as f:
                json.dump(data, f, indent=2)

    # 2. Handle Variances (对应人类实验 init_var > 0)
    if args.variances:
        for v in args.variances:
            fname = output_dir / f"citizens_var{v}.json"
            if fname.exists():
                print(f"[Info] Found {fname}, skipping.")
            else:
                print(f"[Generate] Creating {fname} (Mode: Variance {v})...")
                # 这里传入的 v 就是 init_var
                data = generate_agents_aligned(num_blocks, capacity, density, variance_factor=v)
                with open(fname, 'w') as f:
                    json.dump(data, f, indent=2)

    # --- 3. [New] CSV Mode ---
    if args.csv_map:
        for item in args.csv_map:
            # 格式: msg_07=Human/data.csv
            if "=" not in item:
                print(f"[Error] Invalid format: {item}")
                continue

            label, path_str = item.split("=", 1)
            csv_path = Path(path_str)

            if not csv_path.exists():
                print(f"[Error] Not found: {csv_path}")
                continue

            # 生成 citizens_msg_07.json
            fname = output_dir / f"citizens_{label}.json"
            print(f"[Generate] Creating {fname} from CSV...")

            data = generate_agents_from_csv(csv_path)

            with open(fname, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()