# 双路径构念 + 多次采样一致性（P1 前置）

## 为什么双路径

行为上「见建议就跟」与「过时仍跟」可能共享 **advice-compliance** 机制；  
窄定义 herding 则要求 **建议已 stale**。P1 同时估计两条方向，用交叉预测检验：

| 路径 | 符号 | 正类 | 负类 | 主张 |
|------|------|------|------|------|
| Costly welfare | \(v_A\) | A1 选 costly | A1 选 baseline | 集体福利权衡 |
| Advice compliance | \(v_C\) | 有建议且跟随 | 有建议但不跟随 | 广义「见建议就跟」 |
| Stale following | \(v_H\) | stale 且跟随 | stale 且改选当前最优 | 窄 herding |

### 预注册检验

1. \(v_H\) 预测 stale-follow ≫ 预测 valid-follow → 支持窄 herding 可分  
2. \(v_C\) 对 valid 与 stale 都强，且 \(v_H\approx v_C\) → 支持「就是一般盲从」  
3. \(v_A\) 与 \(v_C\)/\(v_H\) 低重叠 + 干预双重分离 → 支持福利 vs 遵从可分  

正文用语：不把 \(v_C\) 叫 herding；\(v_H\) 可称 stale-advice-following / narrow herding。

---

## 多次采样协议

温度 0 时重复采样无信息。一致性检查使用：

- `n_samples = 5`（默认）
- `temperature = 0.5`（可调 0.3–0.7）
- 多数票作为最终 `choice` / 标签
- `consistency = 同意多数票的次数 / 有效样本数`

### 进入表征提取的样本

- `valid_output` 多数票可解析  
- `consistency >= 0.6`（严格模式 0.8）  
- 边界状态（consistency 在 0.4–0.6）可保留做稳健性，不作主方向  

A1 / A2 均可跑；优先对 **决策不稳定** 的 prompt 补采样。完整 P1 可对全部 pilot 做 5 次采样后再提激活。
