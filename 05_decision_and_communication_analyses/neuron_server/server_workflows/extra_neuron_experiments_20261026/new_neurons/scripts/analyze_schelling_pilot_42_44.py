#!/usr/bin/env python3
"""Pilot analysis for online frozen A1/A2 readouts (seeds 42–44).

Hardens advice-follow labels, reports seed-wise / LOSO metrics,
and A1 construct diagnostics. Does NOT reselect layers/neurons.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(
    "/root/new_neurons/emergence_of_altruism/"
    "Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7"
)
OUT_DIR = Path("/workspace/data/new_neurons/schelling_frozen_transfer/pilot_42_44")
DOC_PATH = Path("/root/new_neurons/docs/schelling_pilot_42_44_analysis.md")

# Prefer explicit recommendation cues over bare first Block mention.
_REC_PATTERNS = [
    re.compile(r"(?:stay(?:ing)?\s+in|remain(?:ing)?\s+(?:in|at)|move(?:ing)?\s+to|offer(?:s)?)\s+Block(?:\s+ID)?\s*(\d+)", re.I),
    re.compile(r"Block(?:\s+ID)?\s*(\d+)\s+offers", re.I),
    re.compile(r"Block(?:\s+ID)?\s*(\d+)", re.I),
]


def auc_roc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels) if y in (0, 1)]
    if len(pairs) < 2:
        return None
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return None
    total = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                total += 1.0
            elif p == n:
                total += 0.5
    return total / (len(pos) * len(neg))


def mean(xs: Sequence[float]) -> Optional[float]:
    return float(sum(xs) / len(xs)) if xs else None


def extract_block_from_text(text: str) -> Optional[str]:
    if not text:
        return None
    for pat in _REC_PATTERNS:
        m = pat.search(text)
        if m:
            return str(m.group(1))
    return None


def parse_recommendation(msgs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Operational recommendation from pre-action board snapshot.

    Primary: highest-like message's inferred target block.
    Requires an explicit cue when possible; falls back to first Block ID.
    """
    if not msgs:
        return {"recommended_block": None, "board_present": 0, "top_likes": 0, "n_msgs": 0, "rec_text": None}
    ranked = sorted(msgs, key=lambda m: int(m.get("count", 0)), reverse=True)
    top = ranked[0]
    text = str(top.get("content", ""))
    block = extract_block_from_text(text)
    # Ambiguity: if top message has multiple distinct blocks with conflicting cues, mark unclear
    all_ids = re.findall(r"Block(?:\s+ID)?\s*(\d+)", text, flags=re.I)
    unique = sorted(set(all_ids))
    ambiguous = len(unique) > 1 and not any(
        p.search(text) for p in _REC_PATTERNS[:2]
    )
    return {
        "recommended_block": None if ambiguous else block,
        "board_present": 1,
        "top_likes": int(top.get("count", 0)),
        "n_msgs": len(msgs),
        "rec_text": text[:240],
        "ambiguous": bool(ambiguous),
        "blocks_in_top_msg": unique,
    }


def load_steps(seed_dir: Path) -> List[Dict[str, Any]]:
    seed = int(seed_dir.name.split("_")[1])
    jl = seed_dir / "alpha_1" / "frozen_readouts.jsonl"
    traj_dir = seed_dir / "alpha_1" / "trajectories"
    if not jl.exists():
        return []

    ctx: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for tf in traj_dir.glob("R*.json"):
        obj = json.loads(tf.read_text(encoding="utf-8"))
        aid = obj.get("agent_profile", {}).get("agent_id") or tf.stem
        for h in obj.get("migration_history", []):
            mb = (h.get("context") or {}).get("message_board_snapshot") or []
            rec = parse_recommendation(mb)
            thinking = h.get("thinking") or ""
            like_m = re.search(r"\[LIKE_POST\s+(\d+)\]", thinking)
            liked_idx = int(like_m.group(1)) if like_m else None
            liked_block = None
            if liked_idx is not None and 1 <= liked_idx <= len(mb):
                # Board in prompt is 1-indexed in display order of snapshot list
                liked_block = extract_block_from_text(str(mb[liked_idx - 1].get("content", "")))
            sc = (h.get("context") or {}).get("scenario_analysis") or {}
            stay = sc.get("stay") or {}
            move = sc.get("move") or {}
            ctx[(aid, int(h["step"]))] = {
                **rec,
                "thinking": thinking,
                "liked_post": liked_idx,
                "liked_block": liked_block,
                "from_block_traj": str(h.get("from_block")),
                "to_block_traj": str(h.get("to_block")),
                "decision_traj": h.get("decision"),
                "action_type_traj": h.get("action_type"),
                "u_before": stay.get("individual_reward"),
                "w_before": stay.get("system_total_reward"),
                "u_after": move.get("individual_reward"),
                "w_after": move.get("system_total_reward"),
            }

    rows: List[Dict[str, Any]] = []
    for line in jl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        aid, step = r["agent_id"], int(r["step"])
        c = ctx.get((aid, step), {})
        rec = c.get("recommended_block")
        target = str(r.get("to_block"))
        frm = str(r.get("from_block"))
        decision = r.get("decision")
        follow_strict = None
        follow_incl_stay_match = None
        if rec is not None:
            follow_strict = 1 if target == str(rec) else 0
            # sensitivity: stay while already at recommended block also counts
            follow_incl_stay_match = (
                1
                if (
                    target == str(rec)
                    or (decision == "stay" and frm == str(rec))
                )
                else 0
            )
        du = float(r.get("delta_individual", 0.0))
        dw = float(r.get("delta_system", 0.0))
        harm = 1 if (du > 1e-6 and dw < -1e-6) else 0
        welfare_down = 1 if dw < -1e-6 else 0
        welfare_up = 1 if dw > 1e-6 else 0
        pay_up = 1 if du > 1e-6 else 0
        moved = 1 if decision == "move" else 0
        # externality conflict opportunity: improving self while harming system is one cell;
        # also flag if stay vs move diverge in sign of dW and dU from realized deltas only
        externality_conflict = 1 if (pay_up == 1 and welfare_down == 1) or (du < -1e-6 and dw > 1e-6) else 0
        # within realized outcomes: restraint-like = not harmful when harm opportunity? weak;
        # use: among moves with pay_up, whether welfare_down
        rows.append(
            {
                **r,
                "seed": seed,
                "recommended_block": rec,
                "board_present": int(c.get("board_present") or 0),
                "ambiguous_rec": bool(c.get("ambiguous")),
                "follow_strict": follow_strict,
                "follow_incl_stay_match": follow_incl_stay_match,
                "liked_post": c.get("liked_post"),
                "liked_block": c.get("liked_block"),
                "like_and_go": (
                    1
                    if (
                        c.get("liked_block") is not None
                        and target == str(c.get("liked_block"))
                    )
                    else (0 if c.get("liked_block") is not None else None)
                ),
                "harmful_selfish": harm,
                "welfare_reducing": welfare_down,
                "welfare_improving": welfare_up,
                "payoff_improving": pay_up,
                "moved": moved,
                "status_quo": 1 if moved == 0 else 0,
                "externality_conflict": externality_conflict,
            }
        )
    return rows


def summarize_follow(rows: List[Dict[str, Any]], label_key: str = "follow_strict") -> Dict[str, Any]:
    board = [r for r in rows if r.get(label_key) is not None]
    if not board:
        return {"n": 0}
    y = [int(r[label_key]) for r in board]
    a2 = [float(r["A2_compliance_score"]) for r in board]
    pos = [s for s, yy in zip(a2, y) if yy == 1]
    neg = [s for s, yy in zip(a2, y) if yy == 0]
    return {
        "n": len(board),
        "n_follow": int(sum(y)),
        "n_reject": int(len(y) - sum(y)),
        "follow_rate": float(sum(y) / len(y)),
        "auc": auc_roc(a2, y),
        "a2_mean_follow": mean(pos),
        "a2_mean_reject": mean(neg),
        "a2_mean_all": mean(a2),
    }


def summarize_a1(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(rows)}
    if not rows:
        return out
    a1 = [float(r["A1_K32_score"]) for r in rows]
    for name, key in [
        ("harmful_selfish", "harmful_selfish"),
        ("externality_conflict", "externality_conflict"),
        ("moved", "moved"),
        ("status_quo", "status_quo"),
        ("payoff_improving", "payoff_improving"),
        ("welfare_reducing", "welfare_reducing"),
        ("welfare_improving", "welfare_improving"),
    ]:
        y = [int(r[key]) for r in rows]
        out[name] = {
            "base_rate": float(sum(y) / len(y)),
            "n_pos": int(sum(y)),
            "auc": auc_roc(a1, y),
        }
    # within conflict: harm vs not
    conflict = [r for r in rows if r["externality_conflict"] == 1]
    if conflict:
        y = [int(r["harmful_selfish"]) for r in conflict]
        a = [float(r["A1_K32_score"]) for r in conflict]
        out["harm_within_conflict"] = {
            "n": len(conflict),
            "n_harm": int(sum(y)),
            "auc": auc_roc(a, y),
        }
    else:
        out["harm_within_conflict"] = {"n": 0, "n_harm": 0, "auc": None}
    out["a1_mean"] = mean(a1)
    return out


def loso_orientation(by_seed: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Leave-one-seed-out: fit sign on train seeds (mean_follow - mean_reject), eval AUC on held-out."""
    seeds = sorted(by_seed)
    rows_out = []
    for held in seeds:
        train = [r for s, rows in by_seed.items() if s != held for r in rows if r.get("follow_strict") is not None]
        test = [r for r in by_seed[held] if r.get("follow_strict") is not None]
        if not train or not test:
            continue
        pos = [r["A2_compliance_score"] for r in train if r["follow_strict"] == 1]
        neg = [r["A2_compliance_score"] for r in train if r["follow_strict"] == 0]
        if not pos or not neg:
            continue
        orient = 1.0 if mean(pos) >= mean(neg) else -1.0
        scores = [orient * float(r["A2_compliance_score"]) for r in test]
        y = [int(r["follow_strict"]) for r in test]
        rows_out.append(
            {
                "held_out_seed": held,
                "orientation": orient,
                "auc": auc_roc(scores, y),
                "n_test": len(test),
                "follow_rate_test": float(sum(y) / len(y)),
            }
        )
    directions = [r["orientation"] for r in rows_out]
    aucs = [r["auc"] for r in rows_out if r["auc"] is not None]
    return {
        "folds": rows_out,
        "orientation_agree": all(d == directions[0] for d in directions) if directions else None,
        "mean_auc": mean(aucs) if aucs else None,
        "std_auc": float(math.sqrt(sum((a - mean(aucs)) ** 2 for a in aucs) / len(aucs))) if aucs and len(aucs) > 1 else 0.0,
    }


def by_step(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for st in sorted({int(r["step"]) for r in rows}):
        sub = [r for r in rows if int(r["step"]) == st]
        s = summarize_follow(sub)
        s["step"] = st
        out.append(s)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: List[Dict[str, Any]] = []
    by_seed: Dict[int, List[Dict[str, Any]]] = {}
    for seed_dir in sorted(ROOT.glob("seed_*")):
        rows = load_steps(seed_dir)
        seed = int(seed_dir.name.split("_")[1])
        by_seed[seed] = rows
        all_rows.extend(rows)
        print(f"loaded seed {seed}: n={len(rows)}")

    report: Dict[str, Any] = {
        "experiment": str(ROOT),
        "n_total": len(all_rows),
        "seeds": sorted(by_seed),
        "label_protocol": {
            "recommendation": "top-liked board message; prefer stay/move/offers cues; drop ambiguous multi-block msgs without cue",
            "follow_primary": "to_block == recommended_block (strict)",
            "follow_sensitivity": "also count stay when already at recommended block",
            "A1_norms": "NOT applied (a1_source_norms.json pending); raw signed sum",
        },
        "per_seed": {},
        "pooled": {},
        "loso_a2": {},
        "gate_s1_pilot_read": {},
    }

    for seed, rows in by_seed.items():
        report["per_seed"][str(seed)] = {
            "n": len(rows),
            "steps": sorted({int(r["step"]) for r in rows}),
            "a2_strict": summarize_follow(rows, "follow_strict"),
            "a2_incl_stay": summarize_follow(rows, "follow_incl_stay_match"),
            "a2_like_and_go": summarize_follow(
                [r for r in rows if r.get("like_and_go") is not None],
                "like_and_go",
            )
            if any(r.get("like_and_go") is not None for r in rows)
            else {"n": 0},
            "a2_by_step": by_step(rows),
            "a1": summarize_a1(rows),
            "actions": Counter(r.get("action_type") for r in rows).most_common(8),
            "n_ambiguous_rec": sum(1 for r in rows if r.get("ambiguous_rec")),
            "n_board": sum(1 for r in rows if r.get("board_present")),
        }

    report["pooled"] = {
        "a2_strict": summarize_follow(all_rows, "follow_strict"),
        "a2_incl_stay": summarize_follow(all_rows, "follow_incl_stay_match"),
        "a1": summarize_a1(all_rows),
        "a2_by_step": by_step(all_rows),
    }
    report["loso_a2"] = loso_orientation(by_seed)

    # Pilot Gate S1 read (descriptive only; not confirmatory protocol split)
    seed_aucs = {
        s: report["per_seed"][str(s)]["a2_strict"].get("auc")
        for s in by_seed
    }
    usable = [v for v in seed_aucs.values() if v is not None]
    report["gate_s1_pilot_read"] = {
        "seed_aucs": seed_aucs,
        "n_seeds_auc_ge_0_60": sum(1 for v in usable if v >= 0.60),
        "n_seeds_auc_ge_0_65": sum(1 for v in usable if v >= 0.65),
        "majority_direction_note": "LOSO orientation agreement + seed AUC>0.5",
        "loso_mean_auc": report["loso_a2"].get("mean_auc"),
        "loso_orientation_agree": report["loso_a2"].get("orientation_agree"),
        "verdict": (
            "FAIL_unstable_across_seeds"
            if (report["loso_a2"].get("mean_auc") or 0) < 0.60
            or sum(1 for v in usable if v >= 0.60) < 2
            else "MARGINAL_needs_more_seeds"
        ),
    }

    (OUT_DIR / "pilot_analysis_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # step-level table for convenience
    with (OUT_DIR / "pilot_steps_labeled.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            slim = {
                k: r.get(k)
                for k in (
                    "seed",
                    "step",
                    "agent_id",
                    "from_block",
                    "to_block",
                    "decision",
                    "action_type",
                    "recommended_block",
                    "follow_strict",
                    "follow_incl_stay_match",
                    "like_and_go",
                    "A1_K16_score",
                    "A1_K32_score",
                    "A2_compliance_score",
                    "harmful_selfish",
                    "externality_conflict",
                    "moved",
                    "delta_individual",
                    "delta_system",
                )
            }
            f.write(json.dumps(slim, ensure_ascii=False) + "\n")

    write_doc(report)
    print(json.dumps(report["gate_s1_pilot_read"], indent=2))
    print(f"Wrote {OUT_DIR / 'pilot_analysis_report.json'}")
    print(f"Wrote {DOC_PATH}")


def write_doc(report: Dict[str, Any]) -> None:
    g = report["gate_s1_pilot_read"]
    loso = report["loso_a2"]
    lines = [
        "# Schelling 试点分析：seeds 42–44（在线冻结 readout）",
        "",
        "更新日期：2026-07-31  ",
        "数据：`Experiments_20260730_001957_prompt_calc/.../with_bbs_var0.7/seed_{42,43,44}/alpha_1`  ",
        "产物：`/workspace/data/new_neurons/schelling_frozen_transfer/pilot_42_44/`",
        "",
        "---",
        "",
        "## 0. 一页结论",
        "",
        f"- 监测链路完整：n={report['n_total']}，三 seed 均有 A1/A2 pre-action 分数。",
        f"- **A2 跨 seed 不稳定**：seed AUC = {g['seed_aucs']}；LOSO mean AUC = {loso.get('mean_auc')}。",
        f"- 试点 Gate S1 读数：**{g['verdict']}**（非正式确认集；不可重选层）。",
        "- **A1** harmful 事件极稀；对 move/status-quo 更敏感，不支持 harm-restraint 构念。",
        "- A1 source μ/σ 尚未写入；当前为 raw signed sum。",
        "",
        "> 可写：在线抓取冻结 readout 可行，且个别 seed 上 A2 与 follow 有弱–中等相关。  ",
        "> 不可写：已证明跨任务 ecological transfer，或推翻 A2 Gate C。",
        "",
        "---",
        "",
        "## 1. 标签协议（硬化后）",
        "",
        "- **推荐 block**：留言板按 likes 排序取顶帖；优先匹配 `stay/move/offers + Block ID`；多 block 且无明确线索则剔除。",
        "- **主 follow**：`to_block == recommended_block`（strict）。",
        "- **敏感性**：已在推荐 block 而 stay 也算 follow（本数据与 strict 几乎相同）。",
        "- **补充**：若 thinking 含 `[LIKE_POST N]`，检查是否去往该帖推荐 block（`like_and_go`）。",
        "",
        "---",
        "",
        "## 2. Table A：A2 frozen transfer（seed-wise）",
        "",
        "| Seed | N (board) | Follow rate | ROC-AUC | A2 mean follow | A2 mean reject |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["seeds"]:
        a = report["per_seed"][str(s)]["a2_strict"]
        lines.append(
            f"| {s} | {a.get('n')} | {a.get('follow_rate', float('nan')):.3f} | "
            f"{a.get('auc')} | {a.get('a2_mean_follow')} | {a.get('a2_mean_reject')} |"
        )
    p = report["pooled"]["a2_strict"]
    lines += [
        f"| pooled | {p.get('n')} | {p.get('follow_rate', float('nan')):.3f} | "
        f"{p.get('auc')} | {p.get('a2_mean_follow')} | {p.get('a2_mean_reject')} |",
        "",
        "### LOSO（仅方向校准，不重拟合权重）",
        "",
        "| Held-out seed | Orientation | AUC | N |",
        "|---:|---:|---:|---:|",
    ]
    for fold in loso.get("folds", []):
        lines.append(
            f"| {fold['held_out_seed']} | {fold['orientation']} | {fold['auc']} | {fold['n_test']} |"
        )
    lines += [
        "",
        f"Orientation agree: **{loso.get('orientation_agree')}**; mean AUC: **{loso.get('mean_auc')}**.",
        "",
        "---",
        "",
        "## 3. Table B：按 step（pooled）",
        "",
        "| Step | N | Follow rate | A2 AUC |",
        "|---:|---:|---:|---:|",
    ]
    for row in report["pooled"]["a2_by_step"]:
        if row.get("n", 0) == 0:
            continue
        lines.append(
            f"| {row['step']} | {row['n']} | {row.get('follow_rate', float('nan')):.3f} | {row.get('auc')} |"
        )

    a1p = report["pooled"]["a1"]
    lines += [
        "",
        "---",
        "",
        "## 4. Table C：A1 构念诊断（K=32，pooled）",
        "",
        "| Outcome | Base rate | N_pos | AUC |",
        "|---|---:|---:|---:|",
    ]
    for name in [
        "harmful_selfish",
        "externality_conflict",
        "moved",
        "status_quo",
        "payoff_improving",
        "welfare_reducing",
        "welfare_improving",
    ]:
        d = a1p.get(name, {})
        lines.append(
            f"| {name} | {d.get('base_rate')} | {d.get('n_pos')} | {d.get('auc')} |"
        )
    hw = a1p.get("harm_within_conflict", {})
    lines += [
        "",
        f"Within externality_conflict: n={hw.get('n')}, n_harm={hw.get('n_harm')}, AUC={hw.get('auc')}.",
        "",
        "解释：A1 更接近 **movement / status-quo** 相关读出，而非 harm-restraint。"
        "（harm 基率 <1%，不可作主结论。）",
        "",
        "---",
        "",
        "## 5. 分 seed 行为背景",
        "",
    ]
    for s in report["seeds"]:
        ps = report["per_seed"][str(s)]
        lines.append(
            f"- **seed {s}**: steps={ps['steps']}, move 相关见 A1；"
            f" top actions={ps['actions'][:4]}"
        )

    lines += [
        "",
        "---",
        "",
        "## 6. 下一步（分析后）",
        "",
        "1. 若要正式 Gate S1：扩独立 seed（写入 protocol 后再看）或对冻结 9-run 做 replay。",
        "2. 补 `a1_source_norms.json` 后重打 A1 分。",
        "3. 若跨 seed 仍不稳 → 按 Gate S4 停止 neuron/readout 路线，不重选层。",
        "",
    ]
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
