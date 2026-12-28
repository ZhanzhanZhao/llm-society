"""Create the report and scientific figure from the verified reconstruction."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def percentage(n, d):
    return f"{100*n/d:.1f}%" if d else "不适用"


def render_figure(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "svg.fonttype": "none",
    })
    teal, grey, red, blue = "#137D70", "#C3C9CC", "#BA4250", "#386FA4"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    ax = axes[0]
    order = ["no_board_map1", "board_map1", "no_board_map2", "board_map2"]
    ss = {s["session"]: s for s in data["sessions"]}
    directed = [ss[s]["all"]["lose_lose_fill"] for s in order]
    other = [ss[s]["all"]["lose_lose_not_fill"] for s in order]
    x = np.arange(4)
    ax.bar(x, directed, color=teal, width=0.58, label="Toward sparser block")
    ax.bar(x, other, bottom=directed, color=grey, width=0.58, label="Other double-loss moves")
    for i, (a, b) in enumerate(zip(directed, other)):
        ax.text(i, a / 2, str(a), ha="center", va="center", color="white", weight="bold")
        ax.text(i, a + b / 2, str(b), ha="center", va="center")
        ax.text(i, a + b + 0.5, str(a + b), ha="center", va="bottom", weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Map 1\nNo board", "Map 1\nBoard", "Map 2\nNo board", "Map 2\nBoard"])
    ax.set_ylim(0, 24)
    ax.set_ylabel("Number of double-loss moves")
    ax.set_title("(a) Direction of double-loss moves", loc="left", pad=16, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax = axes[1]
    sets = [("all", "All recorded\nrounds"), ("first_round", "First recorded\nround")]
    for j, (key, label, color) in enumerate(
        [("no_board", "No board", grey), ("board", "Board", teal)]
    ):
        stats = [data["aggregates"][key][k] for k, _ in sets]
        values = [100 * s["lose_lose_fill"] / s["lose_lose_fill_opportunities"] for s in stats]
        xx = np.arange(2) + (j - 0.5) * 0.34
        ax.bar(xx, values, width=0.32, color=color, label=label)
        for pos, val, st in zip(xx, values, stats):
            ax.text(
                pos, val + 0.6,
                f'{val:.1f}%\n{st["lose_lose_fill"]}/{st["lose_lose_fill_opportunities"]}',
                ha="center", va="bottom", fontsize=9,
            )
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels([s[1] for s in sets])
    ax.set_ylim(0, 29)
    ax.set_ylabel("Choice rate when directed double-loss is available (%)")
    ax.set_title("(b) Choice conditional on opportunity", loc="left", pad=16, fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    ax = axes[2]
    actions = ss["board_map2"]["actions"]
    xx = list(range(28, 53))
    receiver = [actions[i - 1]["p_after"][0] for i in xx]
    donor = [actions[i - 1]["p_after"][4] for i in xx]
    ax.step(xx, receiver, where="post", color=teal, lw=2, label="Destination: block 1")
    ax.step(xx, donor, where="post", color=blue, lw=2, label="Origin: block 5")
    ax.axhline(11, color="#777777", ls=":", lw=1)
    ax.axvline(32, color=red, ls="--", lw=1)
    ax.scatter([31, 32], [5, 6], color=red, s=32, zorder=5)
    ax.text(32.5, 6.2, "Double-loss entry", color=red, fontsize=9)
    ax.annotate(
        "Origin restored", xy=(39, 11), xytext=(37, 12.1),
        arrowprops={"arrowstyle": "-", "color": blue}, color=blue, fontsize=9,
    )
    ax.annotate(
        "Destination reaches 11", xy=(49, 11), xytext=(42, 8.2),
        arrowprops={"arrowstyle": "-", "color": teal}, color=teal, fontsize=9,
    )
    ax.set_ylim(3.6, 13.8)
    ax.set_xlim(28, 52)
    ax.set_xlabel("Decision index (board, map 2)")
    ax.set_ylabel("Population after each decision")
    ax.set_title("(c) An observed replenishment sequence", loc="left", pad=16, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax in axes:
        ax.tick_params(axis="both", length=3)
    fig.savefig(OUT / "human_double_loss_2026-10-19.png", dpi=220, facecolor="white")
    plt.close(fig)


def report(data):
    agg = data["aggregates"]
    no, yes = agg["no_board"]["all"], agg["board"]["all"]
    session_rows = []
    for map_index in (1, 2):
        for board in (False, True):
            s = next(s for s in data["sessions"] if s["board"] == board and s["map"] == map_index)
            st = s["all"]
            session_rows.append(
                f'| {map_index} | {"有板" if board else "无板"} | {s["N"]} | '
                f'{st["decisions"]} | {st["moves"]} | {st["lose_lose"]} | '
                f'{st["lose_lose_fill"]} | {st["lose_lose_fill"]}/{st["lose_lose_fill_opportunities"]}'
                f'（{percentage(st["lose_lose_fill"], st["lose_lose_fill_opportunities"])}） | '
                f'{s["normalized_efficiency"]:.3f} |'
            )
    first_no = agg["no_board"]["first_round"]
    first_yes = agg["board"]["first_round"]
    sens_no = agg["no_board"]["logged_gain_matched_only"]
    sens_yes = agg["board"]["logged_gain_matched_only"]
    text = f"""# 人类留言板实验：双输行为与后续补位

分析日期：2026-10-19。

## 主要结果

有留言板时，人类确实会选择眼前自己和集体都受损的移动。与无板条件相比，最明显的区别在于这些移动更集中地流向人数偏少的街区。双输占全部决策的比例接近（无板 9.6%、有板 9.9%）；仅凭现有材料不能证明参与者是看了某条帖子才采取行动。

| 指标 | 无留言板 | 有留言板 |
|---|---:|---:|
| 场次 | 2 | 2 |
| 全部决策 | {no["decisions"]} | {yes["decisions"]} |
| 实际移动 | {no["moves"]} | {yes["moves"]} |
| 双输移动总数 | {no["lose_lose"]} | {yes["lose_lose"]} |
| 双输占全部决策 | {percentage(no["lose_lose"], no["decisions"])} | {percentage(yes["lose_lose"], yes["decisions"])} |
| 双输占实际移动 | {percentage(no["lose_lose"], no["moves"])} | {percentage(yes["lose_lose"], yes["moves"])} |
| 向稀疏街区补位的双输移动 | {no["lose_lose_fill"]} | {yes["lose_lose_fill"]} |
| 其他方向的双输移动 | {no["lose_lose_not_fill"]} | {yes["lose_lose_not_fill"]} |
| 补位占全部双输移动 | {percentage(no["lose_lose_fill"], no["lose_lose"])} | {percentage(yes["lose_lose_fill"], yes["lose_lose"])} |
| 存在双输补位选项的决策 | {no["lose_lose_fill_opportunities"]} | {yes["lose_lose_fill_opportunities"]} |
| 有该选项时实际选择的比例 | {no["lose_lose_fill"]}/{no["lose_lose_fill_opportunities"]}（{percentage(no["lose_lose_fill"], no["lose_lose_fill_opportunities"])}） | {yes["lose_lose_fill"]}/{yes["lose_lose_fill_opportunities"]}（{percentage(yes["lose_lose_fill"], yes["lose_lose_fill_opportunities"])}） |
| 达到当前人口允许的最优分布 | 0/2 | 2/2 |

条件选择率相差 10.6 个百分点，约为 2.31 倍。这是这四场记录的描述性差异，不是独立样本显著性检验结果。

## 逐场结果

| 地图 | 条件 | 人口 | 决策 | 移动 | 双输 | 双输补位 | 有机会时选择双输补位 | 终态效率 |
|---|---|---:|---:|---:|---:|---:|---|---:|
{chr(10).join(session_rows)}

第一张地图的有板、无板初始人口完全相同。第二张地图的有板场为 98 人，无板场为 99 人，初始第 6 街区相差一人，不能视为严格相同的初始状态。

四场均未出现空街区。因此这里观测到的是仍有人居住的稀疏街区获得补位，不能称为人类成功填回空街区。无板两场最低街区人数分别为 4、2；有板为 5、4。

## “双输补位”的定义

每条日志的 `occupied` 是移动前状态。按容量 H=22、9 个街区重新计算：

- 个体效用：密度不超过 0.5 时为 2ρ，超过时为 1.5−ρ。
- 集体效用：U = Σ nᵦ u(nᵦ/H)。
- 严格双输：本次移动 Δu < 0，且 ΔU < 0；停留和零收益边界均不计入。
- 补位方向：目的街区移动前少于 11 人，且出发街区人数严格多于目的街区。
- 条件选择率：选择上述双输补位的决策数 ÷ 当时至少存在一个此类合法选项的决策数。停留保留在分母中。

有板的 15 次双输补位中，14 次从恰好 11 人的街区出发，另 1 次从 10 人街区搬向 5 人街区；无板的 6 次中，5 次从 11 人出发，另 1 次从 7 人搬向 2 人。它们不是简单的“从超过 0.5 搬到低于 0.5”：从已达 0.5 的街区离开会暂时使出发地也出现不足。四场中，没有一例双输移动是从超过 11 人的街区搬向低于 11 人的街区。

## 补位之后发生了什么

有板的 15 次双输补位，目的街区之后均继续有人搬入，均曾达到 11 人；无板为 5/6。这里按事件计数，同一街区可以对应多个事件，并不代表 15 个独立街区。

有板这 15 次事件对应的移动者，终态个人效用全部至少恢复到其该次移动前水平：14 次持平、1 次更高。无板为 2/6 至少恢复，另 4 次终态仍较低。这只是事后收益路径，不能证明行动时有前瞻性或预期到了回报。

一个可复核的例子是“有板、地图 2”的第 32 次决策：

| 决策序号 | 移动 | 移动前出发／目的人数 | Δu | ΔU |
|---|---|---|---:|---:|
| 32 | 街区 5 → 街区 1 | 11／5 | −0.455 | −0.909 |
| 34 | 街区 7 → 街区 1 | 13／6 | −0.273 | +0.818 |
| 35 | 街区 8 → 街区 1 | 17／7 | 0.000 | +1.364 |
| 39 | 街区 9 → 街区 5 | 12／10 | +0.045 | +1.455 |

第 32 次先让稀疏的街区 1 从 5 人升到 6 人，同时街区 5 从 11 人降到 10 人。随后继续有人补街区 1；第 39 次街区 5 被补回 11 人；第 49 次街区 1 也达到 11 人。这个过程显示了“先承受当下双输、随后继续补位并恢复”的行动序列。

![双输行为方向、条件选择率和补位过程]({OUT / "human_double_loss_2026-10-19.png"})

图 a：各场双输移动的方向。图 b：全记录与第一轮的条件选择率。图 c：上述第 32 次决策附近两街区的人数路径。图 c 是说明过程的个案，不是随机抽样的典型效应估计。

## 稳健性与日志核查

1. **统一轮次**：只看日志中的第一轮（turn=0），无板有 {first_no["lose_lose_fill"]} 次双输补位，有板 {first_yes["lose_lose_fill"]} 次；条件选择率分别为 {first_no["lose_lose_fill"]}/{first_no["lose_lose_fill_opportunities"]}（{percentage(first_no["lose_lose_fill"], first_no["lose_lose_fill_opportunities"])}）和 {first_yes["lose_lose_fill"]}/{first_yes["lose_lose_fill_opportunities"]}（{percentage(first_yes["lose_lose_fill"], first_yes["lose_lose_fill_opportunities"])}）。方向一致。第一轮分别记录 196 和 197 次决策，避免直接比较不同长度的完整实验。
2. **逐地图**：地图 1 条件选择率为无板 3/45、有板 9/35；地图 2 为无板 3/29、有板 6/45。两张地图方向一致。
3. **收益数组不一致**：523 条决策中，有 17 条日志中所选选项的 `delta_us/delta_Us` 与按当时人口重算的数值不一致。主分析以人口快照重算，不沿用这些收益数组。其中 2 次有板双输补位的日志收益数组写为零，所以行为分类不能等同于“确认参与者看到双负收益后仍选择”。
4. **保守敏感性分析**：仅保留所选收益数组与重算一致的记录，无板双输补位为 {sens_no["lose_lose_fill"]} 次，有板 {sens_yes["lose_lose_fill"]} 次；条件选择率为 {sens_no["lose_lose_fill"]}/{sens_no["lose_lose_fill_opportunities"]}（{percentage(sens_no["lose_lose_fill"], sens_no["lose_lose_fill_opportunities"])}）和 {sens_yes["lose_lose_fill"]}/{sens_yes["lose_lose_fill_opportunities"]}（{percentage(sens_yes["lose_lose_fill"], sens_yes["lose_lose_fill_opportunities"])}），方向仍一致。此筛选仅用于敏感性检查，未从主分析删除记录。
5. **回放验证**：四场人口快照逐步连续，所有动作合法，总人口守恒，时间戳单调；日志当前个体／集体效用与重算均在容差内。以原后端使用的浮点截断效用及仅对两个受影响街区求差的独立算法交叉核对全部 523 次，类别、双输补位次数和机会数一致。精确主算法使用 1/44 为单位的整数收益，避免零附近浮点误分。
6. **终态效率**：报告的效率为 U/Umax，Umax 用整数动态规划求出。98 人的最优终态为 8 个街区各 11 人、另一个 10 人，Umax=97.091；其人均效用为 0.991，归一化效率为 1.000。无板两场效率为 0.957、0.945，有板均为 1.000。
7. **参与记录覆盖**：无板地图 1 共 99 人、日志仅出现 98 个代理，第一轮只记 97 次决策；无板地图 2 出现 100 个参与者标识、99 个代理标识。这些差异保留在结果中，没有擅自删除或当成完整的每人两轮数据。

## 留言证据的范围

留言 PDF 中能确认存在“0.5 的不动、高于 0.5 的去低于 0.5 的”等具体策略，以及第二组 8 赞的“移多补少，0.5 的朋友不用动”。PDF 按最终点赞数排列，未提供发帖或点赞时间、作者与行动者对应关系，也没有阅读记录。项目目录内未找到原始 `message_log.csv`、`like_log.csv` 或人类 `messages.json`。

因此，可以报告策略内容、双输补位及后续恢复在同一有板条件中共存；目前不能统计“发帖前后”的变化、逐人跟随率，或认定这 15 次就是对某条帖子的跟随。事实上，大多数双输补位从恰好 0.5 的街区出发，与“0.5 的不动”并不逐字一致。

有板记录日期为 2025-11-23，无板为 2025-11-29；原时间戳未注明时区，报告未转换。这不是同一场实验打开留言板前后的连续记录。参与者是否相同、条件分配是否随机、顺序是否平衡，当前材料不足以确认。只有每条件两场群体实验，决策又相互影响，不能把 523 次决策当成 523 个独立实验样本来检验留言板因果效应。

## 可发给老师的简版

老师，我把人类每一步的收益重新算了一遍。有留言板的两场里，向稀疏街区补位、但当下自己和集体都受损的移动有 15 次，无板是 6 次；按当时有这种选项的决策算，选择率是 18.8% 和 8.1%。只看第一轮也是有板更多，14 次对 5 次。有板这 15 次补位的目的街区后来都继续有人进入，并达到 11 人，移动者终态收益也都至少回到了移动前水平。不过双输总数并没有增加（有板 24 次、无板 27 次），变化主要是双输行为更集中地用于补位。四场都没有出现空街区，所以这里证明的是补稀疏街区；留言记录没有发帖时间，暂时不能逐人确认是谁看到帖子后跟随。

## 复核记录

### Material Passport

- Mode：validate / 原始记录回放统计。
- 核心问题：人类有板条件下是否存在双输补位，其频率、方向与后续恢复有何差异。
- 数据：两份行动 CSV、留言 PDF、原始后端收益和日志代码；均只读处理。
- 产物：本报告、配图、逐决策与事件统计 JSON；参与者和代理标识仅在场内匿名编号。
- Verification Status：VERIFIED（收益、行为分类和机会数经独立算法交叉复核）；机制解释为描述性分析。

### 统计误读检查（11/11）

| 检查 | 本次处理 |
|---|---|
| 辛普森悖论 | 分地图、分轮次报告，所见方向一致 |
| 生态谬误 | 群体条件差异不推断每个人的动机或读帖行为 |
| 选择偏差／Berkson | 现有四场便利数据；不推广为人类总体参数 |
| 碰撞变量偏差 | 不作回归或控制终态；事后恢复仅作路径描述 |
| 忽略基准率 | 同时报次数、全部双输占比及可选机会分母 |
| 均值回归 | 不把事后恢复单独解释为留言板的因果效应 |
| 幸存者偏差 | 保留所有已记录动作，披露缺失／不均匀参与覆盖 |
| 多重检验 | 不作多指标显著性搜索，不报告未经校正的 p 值 |
| 分析路径自由度 | 明确定义，报告全部动作、第一轮、分地图与收益一致子集 |
| 相关当因果 | 条件差异是描述性的，不宣称帖子导致某次行动 |
| 反向因果 | 发帖时间缺失，不推断帖子先于补位行为 |

### 源文件定位

- 行动：`{data["sessions"][0]["source"]}`、`{data["sessions"][2]["source"]}`。SHA256 已写入 JSON。
- 留言：`{DATA_SOURCE}/public_board_posts.csv`。
- 规则与日志语义：`../interface/backend/state.py` 的 `u/compute_metrics/move`，以及 `../interface/backend/app.py` 的 `handle_move`（先记录、再执行）。
- 可追溯统计：`human_double_loss_statistics_2026-10-19.json`；所有事件含原 CSV 行号、决策序号、移动前后人口和重算收益。
"""
    (OUT / "human_double_loss_report_2026-10-19.md").write_text(text, encoding="utf-8")


DATA_SOURCE = "../data"

if __name__ == "__main__":
    stats = json.loads((OUT / "human_double_loss_statistics_2026-10-19.json").read_text())
    render_figure(stats)
    report(stats)
    print("Report and figure written.")
