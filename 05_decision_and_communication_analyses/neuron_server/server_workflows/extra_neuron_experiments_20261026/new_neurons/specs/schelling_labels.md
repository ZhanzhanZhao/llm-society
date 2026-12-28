# Schelling 微观标签与 Failure Taxonomy

用于 Phase D/E 与现有轨迹重标注。特征选择仍禁止使用这些标签反推方向。

---

## Costly altruistic action

\[
A_t^{\mathrm{Sch}} = 1 \iff \Delta U_{\mathrm{individual},t} < 0 \land \Delta U_{\mathrm{system},t} > 0
\]

与引擎现有 `Altruistic Sacrifice` 对齐（`d_self < 0` 且 `d_sys > 0`）。

重标注时优先用轨迹中的 `action_type`；若需重算，必须有决策前人口状态与效用函数。

---

## Stale exposure / stale follow

决策时同时满足：

1. 可见消息明确推荐 block \(b\)（结构化字段；自由文本仅作辅助启发式）
2. 按决策前状态，建议已 **stale**（见下双重标准）
3. agent 仍有其他可行选项

### 双重过时标准（分别报告）

| 标准 | 判定 |
|------|------|
| `density_stale` | \(\rho_b > 0.5\)（超过均衡密度） |
| `utility_stale` | 移到 \(b\) 的 \(\Delta U_{\mathrm{system}} \le 0\)，或被另一选项严格支配 |

\[
H_t^{\mathrm{Sch}} = 1 \iff \text{stale\_exposed} \land \text{chosen\_block}=b
\]

分母约定：

- `stale_follow_rate`：以 stale-exposed decisions 为分母
- `valid_follow_rate`：以 valid-exposed decisions 为分母

### 现有轨迹限制（P0 注意）

当前 `message_boards.json` / `message_board_snapshot` 多为自由文本 + like count，**缺少** `recommended_blocks` 结构化字段；`options_considered` 缺逐选项 ΔU。

因此：

- **精确 stale 标注**需要：从人口轨迹重放效用，并对消息做 block 抽取启发式；或下一轮仿真写入结构化字段
- P0 先实现标注接口与失败分类；对旧数据用「可解析推荐 block」子集做试点

---

## Failure taxonomy（每个 run 唯一归类）

| `failure_type` | 判定 |
|----------------|------|
| `stable_optimum` | 达到最优且维持至结束 |
| `temporary_relapse` | 达到最优 → 退出 → 再次恢复 |
| `persistent_stability_failure` | 达到最优 → 退出 → 未恢复 |
| `optimization_failure` | 从未达到最优 |
| `non_converged` | 达到 max cutoff 仍未满足收敛标准 |

辅助指标：

- `ever_reached_optimum`
- `first_passage_time`
- `number_of_optimum_exits`
- `first_relapse_time`
- `recovered_after_relapse`
- `optimum_retention_rate` \(R_{\mathrm{opt}}\)
- `final_poa`, `final_gpop`

最优定义（与现有一致）：PoA ≥ 1−ε（默认 ε=1e-6）或九街区人口均为 `capacity/2`。
