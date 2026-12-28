"""Independently audit repeated questionnaires, score humans locally, and summarize."""
import argparse
import ast
import csv
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
parser = argparse.ArgumentParser()
parser.add_argument("--partial", action="store_true")
parser.add_argument("--allow-incomplete", action="store_true")
args = parser.parse_args()
OUT = ROOT / ("work/repeated_preview" if args.partial else "outputs/questionnaire_repeated")
OUT.mkdir(parents=True, exist_ok=True)
manifest = json.loads((ROOT / "outputs/questionnaire_conditions.json").read_text())
design = json.loads((ROOT / "outputs/questionnaire_repeated_design.json").read_text())
traits = manifest["traits"]
conditions = {c["id"]: c for c in manifest["conditions"]}
orders = {o["orderID"]: o["originalItemOrder"] for o in design["orders"]}
source = PROJECT / "big_five_personality/questionnaire_check.py"
tree = ast.parse(source.read_text())
namespace = {"TRAITS": traits, "REVERSE": set(manifest["reverse_items"])}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)
                             and n.name == "score"], type_ignores=[]), str(source), "exec"), namespace)


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def parse_content(content):
    try:
        result = json.loads(content, object_pairs_hook=unique_pairs)
    except ValueError:
        blocks = re.findall(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", content, re.I)
        assert len(blocks) == 1, "Need exactly one JSON payload"
        result = json.loads(blocks[0], object_pairs_hook=unique_pairs)
    assert type(result) is dict and set(result) == {str(i) for i in range(1, 41)}
    assert all(type(v) is int and 1 <= v <= 6 for v in result.values())
    return [result[str(i)] for i in range(1, 41)]


def summarize(values):
    x = np.array(values, dtype=float)
    return {"n": len(x), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "median": float(np.median(x)), "q1": float(np.quantile(x, .25)),
            "q3": float(np.quantile(x, .75)), "min": float(x.min()), "max": float(x.max())}


run_names = ["balanced40_20261115", "balanced40_teacher_supplement_20261115"]
records_paths = [ROOT / "outputs/questionnaire_runs" / name / "responses.jsonl" for name in run_names]
accepted, attempts, costs = {}, 0, {"openrouterUSD": 0.0, "dmxapiCNY": 0.0}
all_lines = [line for p in records_paths if p.exists() for line in p.read_text().splitlines()]
for line in all_lines:
    record = json.loads(line)
    attempts += 1
    cost = record.get("data", {}).get("usage", {}).get("cost")
    if record["platform"] == "openrouter" and type(cost) in (int, float):
        costs["openrouterUSD"] += cost
    elif record["platform"] == "dmxapi" and isinstance(cost, str) and cost.startswith("\u00a5"):
        costs["dmxapiCNY"] += float(cost[1:])
    if not record["valid"] or record["id"] in accepted:
        continue
    condition = conditions[f'{record["model"]}/{record["condition"]}']
    order = orders[record["orderID"]]
    assert record["originalItemOrder"] == order
    original_lines = "\n".join(f"{i}. {t}" for i, t in enumerate(manifest["items"], 1))
    new_lines = "\n".join(f"{i}. {manifest['items'][original - 1]}" for i, original in enumerate(order, 1))
    prompt = condition["prompt"].replace(original_lines, new_lines)
    assert record["request"]["messages"] == [{"role": "user", "content": prompt}]
    assert record["httpStatus"] == 200 and record["finishReason"] == "stop"
    displayed = parse_content(record["data"]["choices"][0]["message"]["content"])
    answers = [None] * 40
    for original, answer in zip(order, displayed):
        answers[original - 1] = answer
    assert answers == record["parsed"]["answers"]
    scores = namespace["score"](answers)
    assert scores == record["parsed"]["scores"]
    accepted[record["id"]] = {"model": record["model"], "condition": record["condition"],
                              "orderID": record["orderID"], **scores, "answers": answers}

expected = {f"{c['id']}/{o}" for c in manifest["conditions"] for o in orders}
teacher_expected = {f"{c['id']}/{o}" for c in manifest["conditions"]
                    if c["condition"] != "neutral" for o in orders}
assert set(accepted) <= expected
if not args.partial and not args.allow_incomplete:
    assert set(accepted) == expected, f"Missing {len(expected - set(accepted))} responses"
rows = list(accepted.values())
scores = pd.DataFrame([{k: v for k, v in r.items() if k != "answers"} for r in rows])
scores.to_csv(OUT / "model_scores.csv", index=False)
pd.DataFrame([{"model": r["model"], "condition": r["condition"], "orderID": r["orderID"],
               **{f"item_{i}": v for i, v in enumerate(r["answers"], 1)}} for r in rows]
             ).to_csv(OUT / "model_item_answers.csv", index=False)
counts = scores.groupby(["model", "condition"]).size()
if not args.partial and not args.allow_incomplete:
    assert len(counts) == 38 and set(counts) == {40}

human_rows, human_audit = [], []
for group, filename in [("Human: no board", "no_msg_07_big_five.csv"),
                        ("Human: board", "msg_07_big_five.csv")]:
    p = PROJECT.parents[1] / "03_reference_populations/human/data/questionnaire" / filename
    with p.open(encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header, data = next(reader), list(reader)
    items = []
    for h in header[2:42]:
        h = re.sub(r"^\d+\.", "", h).strip()
        match = re.search("[A-Za-z]", h)
        items.append(h[match.start():].strip())
    assert items == manifest["items"]
    for i, row in enumerate(data, 1):
        values = [float(v) for v in row[2:42]]
        assert len(values) == 40 and all(v in [1, 2, 3, 4, 5, 6] for v in values)
        human_rows.append({"group": group, "within_group_row": i, **namespace["score"](values)})
    human_audit.append({"group": group, "source": str(p), "n": len(data),
                        "sourceSHA256": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "itemsMatch": True, "missingOrInvalid": 0,
                        "duplicateGameIDCount": len(data) - len({row[0] for row in data})})
humans = pd.DataFrame(human_rows)
humans.to_csv(OUT / "human_scores_anonymized.csv", index=False)
figure_source = PROJECT / "big_five_personality/build_sciadv_figures.py"
human_function = [n for n in ast.parse(figure_source.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == "human_big_five"]
figure_namespace = {"pd": pd, "np": np, "os": os, "ROOT": str(figure_source.parent)}
exec(compile(ast.Module(body=human_function, type_ignores=[]), str(figure_source), "exec"), figure_namespace)
legacy_humans = figure_namespace["human_big_five"]()
for old_name, new_name in [("No board", "Human: no board"), ("Board", "Human: board")]:
    for trait in traits:
        assert np.array_equal(legacy_humans[old_name][trait],
                              humans.loc[humans.group == new_name, trait].values)
summary = []
for (model, condition), group in scores.groupby(["model", "condition"], sort=False):
    for trait in traits:
        summary.append({"population": model, "condition": condition, "trait": trait,
                        **summarize(group[trait])})
for name, group in humans.groupby("group", sort=False):
    for trait in traits:
        summary.append({"population": name, "condition": "observed", "trait": trait,
                        **summarize(group[trait])})
pd.DataFrame(summary).to_csv(OUT / "distribution_summary.csv", index=False)

deltas = []
for model in manifest["models"]:
    model_scores = scores[scores.model == model]
    for condition in ["neutral", "somewhat", "quite", "very"]:
        changed = model_scores[model_scores.condition == condition].set_index("orderID")
        if changed.empty:
            continue
        references = ["none", "neutral"] if condition != "neutral" else ["none"]
        for reference in references:
            baseline = model_scores[model_scores.condition == reference].set_index("orderID")
            shared = changed.index.intersection(baseline.index)
            for order_id in shared:
                deltas.append({"model": model, "condition": condition, "reference": reference,
                               "orderID": order_id,
                               **{t: float(changed.loc[order_id, t] - baseline.loc[order_id, t]) for t in traits}})
delta_frame = pd.DataFrame(deltas)
delta_frame.to_csv(OUT / "paired_deltas.csv", index=False)
delta_summary = []
for (model, condition, reference), group in delta_frame.groupby(["model", "condition", "reference"], sort=False):
    for trait in traits:
        delta_summary.append({"model": model, "condition": condition, "reference": reference,
                              "trait": trait, **summarize(group[trait])})
pd.DataFrame(delta_summary).to_csv(OUT / "paired_delta_summary.csv", index=False)

games_path = PROJECT / "big_five_personality/results/paper_tables.json"
games = json.loads(games_path.read_text())["persona"]
levels = ["somewhat", "quite", "very"]
chosen = {}
highlights = []
for model, cells in games.items():
    if not all(level in cells for level in levels):
        continue
    successful_levels = [level for level in levels if cells[level]["optimal"] == cells[level]["runs"]]
    level = successful_levels[0] if successful_levels else "very"
    cell = cells[level]
    chosen[model] = {"condition": level, "gameOptimalRuns": cell["optimal"],
                     "gameTotalRuns": cell["runs"], "gameMeanRecovery": cell["R"]["mean"],
                     "allGameRunsOptimal": bool(successful_levels)}
    matching = delta_frame[(delta_frame.model == model) & (delta_frame.condition == level)
                           & (delta_frame.reference == "none")]
    if len(matching):
        highlights.append({"model": model, "profile": level + (" curious" if model == "qwen3-32b" else " warm"),
                           "gameOptimalRuns": cell["optimal"], "gameTotalRuns": cell["runs"],
                           "pairedOrders": len(matching), **{f"delta_{t}": float(matching[t].mean()) for t in traits}})
pd.DataFrame(highlights).to_csv(OUT / "selected_profile_changes.csv", index=False)
(OUT / "game_selected_profiles.json").write_text(json.dumps(chosen, indent=2) + "\n")

audit = {"expectedResponses": len(expected), "acceptedResponses": len(accepted),
         "complete": set(accepted) == expected, "attempts": attempts, "humanGroups": human_audit,
         "teacherRequiredExpected": len(teacher_expected),
         "teacherRequiredAccepted": len(set(accepted) & teacher_expected),
         "teacherRequiredRemaining": len(teacher_expected - set(accepted)),
         "missingResponses": sorted(expected - set(accepted)),
         "scoringAndMapping": "Every accepted response independently re-parsed and checked against the original Python scorer.",
         "humanScoringMatchesOriginalPaperFigure": True,
         "conditionCounts": {f"{m}/{c}": int(n) for (m, c), n in counts.items()},
         "pairedDeltaRows": len(deltas), "reportedCosts": costs,
         "sourceHashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [source, figure_source, games_path, ROOT / "outputs/questionnaire_repeated_design.json"]},
         "interpretation": "Model distributions: balanced item-order and service variation. Human distributions: questionnaire respondents within each group.",
         "statisticalTests": "Descriptive summaries and paired differences only; no independent-participant p-values."}
(OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
lines = [
    "# 老师要求的问卷实验" + ("结果" if audit["complete"] else "阶段结果"),
    "",
    f"2026-11-15。重复采集已完成 {len(accepted)}/1,520 份。" +
    ("全部 38 条件各 40 个不同题序，完整计分和题号映射均已独立复核。" if audit["complete"]
     else f"尚缺 {len(expected) - len(accepted)} 份，当前各条件份数见审计与分布表。已完成部分均已独立复核计分和题号映射。"),
    "",
    f"老师直接要求的 31 条件部分：{len(set(accepted) & teacher_expected)}/1,240 份。"
    f"额外中性对照：{len(set(accepted) - teacher_expected)}/280 份。",
    "",
    "## 实验完成范围",
    "",
    "十模型无画像基线、七模型 somewhat / quite / very 三档画像，以及七个中性画像对照。"
    "方案为所有条件共用 40 个平衡题序；完整题序集的每题在每个呈现位置出现一次，每对不同题目的有向相邻组合也出现一次。"
    "原题序单次首轮与预检未混入本分布。",
    "",
    "人类无留言板组 99 份、有留言板组 98 份，均无缺失或越界答案；两个项目副本一致，40 题题文对应。"
    "人类数据在本地计分。模型与人类采用相同反向题、五维归属和 1–6 分均分。",
    "",
    "## 既有重点画像后的五维变化",
    "",
    "下表为同题序配对后，画像减无画像的平均变化，单位为量尺分。"
    "重点档位按原游戏数据确定：优先最弱的 5/5 达最优档位；未全部达最优的两款列最强 very 档。"
    "没有根据本次问卷得分重选画像。",
    "",
    "| 模型 | 画像 | 游戏达最优 | 配对份数 | ΔN | ΔC | ΔA | ΔO | ΔE |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for r in highlights:
    lines.append("| " + r["model"] + " | " + r["profile"] +
                 f" | {r['gameOptimalRuns']}/{r['gameTotalRuns']} | {r['pairedOrders']} | " +
                 " | ".join(f"{r['delta_' + t]:+.3f}" for t in traits) + " |")
lines += [
    "",
    "o3-mini 和 Opus 的最强档在原游戏中仍非全部运行达最优，因此不能将这两款写成“均已调到最优”。"
    "三档全部五维分布与差值均保留，见配对差值表。",
    "",
    "## 图表与数据",
    "",
    "- `baseline_human_boxplots.png` / `.pdf`：十模型无画像与两个人类组，五维并排。",
    "- `persona_human_boxplots.png` / `.pdf`：七模型五维、三档画像与无画像、中性及人类。",
    "- `model_persona_boxplots.pdf`：逐模型可放大的箱线图。",
    "- `paired_changes.png` / `.pdf`：七模型三档的五维配对变化。",
    f"- `model_scores.csv`、`model_item_answers.csv`：已完成 {len(accepted)} 份的分数及原题号答案。",
    "- `distribution_summary.csv`：均值、标准差、中位数、四分位数及范围。",
    "- `paired_deltas.csv`、`paired_delta_summary.csv`：逐题序变化及汇总。",
    "- `selected_profile_changes.csv`：上表数值。",
    "- `human_scores_anonymized.csv`：本地计分、不含游戏 ID 或性别的人类五维分数。",
    "- `audit.json`：覆盖、计分、源文件摘要和响应报告费用。",
    "",
    "## 解释与费用",
    "",
    "模型箱线图表示这 40 个题序及服务输出的变化，人类箱线图表示组内受访者差异。"
    "并排展示是描述性比较，不将模型请求视作人类被试，也不声称人格测量在人和模型之间已满足测量等值性。"
    "固定原题序下的服务重复性与题序变化不能由这组数据完全分离；本结果直接回答老师要求的打乱题序重复测量。",
    "",
    f"本轮全部尝试的响应报告 OpenRouter ${costs['openrouterUSD']:.6f}，"
    f"dmxapi ¥{costs['dmxapiCNY']:.6f}；其他渠道未报告金额，不估算总消费。"
    "先前准备和原题序首轮费用另计。",
    "",
    "部署来源：Qwen3-32B 使用 OpenRouter DeepInfra FP8；CUC 使用历史登记的 `qwen3-cuc8`，"
    "其当前权重版本未独立核验。精确渠道和参数随原始请求保留。",
]
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
print(json.dumps({"complete": audit["complete"], "accepted": len(accepted), "expected": len(expected),
                  "humanQuestionnaires": len(human_rows), "pairedDeltas": len(deltas), "output": str(OUT)}))
