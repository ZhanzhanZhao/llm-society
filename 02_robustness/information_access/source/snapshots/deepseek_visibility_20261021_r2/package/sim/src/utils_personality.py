import numpy as np


def calculate_big_five_scores(question_scores):
    """
    计算大五人格得分 (CBF-PI-B 40题版).
    输入: question_scores (list of float), 长度应为40，对应CSV中的 Q1-Q40.
    输出: 格式化的字符串 (e.g., "Neuroticism: 3.2/6, ...")
    """
    if len(question_scores) != 40:
        return "Unknown Personality (Data Error)"

    # 1. 处理反向计分 (题目: 5, 8, 13, 15, 18, 32, 36)
    # 对应索引 (0-based): 4, 7, 12, 14, 17, 31, 35
    reverse_indices = [4, 7, 12, 14, 17, 31, 35]

    # 复制列表，避免修改原始数据
    processed_scores = list(question_scores)

    # 假设量表是1-6分，反向公式: 7 - score
    for idx in reverse_indices:
        processed_scores[idx] = 7 - processed_scores[idx]

    # 2. 维度映射 (CBF-PI-B 顺序通常为: N, C, A, O, E 循环)
    # 0->N, 1->C, 2->A, 3->O, 4->E, 5->N ...
    trait_names = ['Neuroticism', 'Conscientiousness', 'Agreeableness', 'Openness', 'Extraversion']
    traits_data = {name: [] for name in trait_names}

    for i, score in enumerate(processed_scores):
        trait_key = trait_names[i % 5]
        traits_data[trait_key].append(score)

    # 3. 计算均值并生成字符串
    descriptions = []
    for name in trait_names:
        avg = np.mean(traits_data[name])
        # 保留一位小数，如 3.5/6
        descriptions.append(f"{name}: {avg:.1f}/6")

    # 结果示例: "Neuroticism: 3.2/6, Conscientiousness: 4.5/6, ..."
    desc_str = ", ".join(descriptions)

    return desc_str