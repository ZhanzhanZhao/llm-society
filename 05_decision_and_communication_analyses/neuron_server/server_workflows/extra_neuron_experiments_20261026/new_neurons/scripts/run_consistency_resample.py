#!/usr/bin/env python3
"""Multi-sample behavioral consistency for A1/A2 (majority vote + dual-path labels)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM  # noqa: E402
from lib.parsing import label_a1, label_a2, parse_option_id  # noqa: E402


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _majority(choices: List[Optional[str]]) -> Tuple[Optional[str], float, List[str]]:
    valid = [c for c in choices if c is not None]
    if not valid:
        return None, 0.0, []
    cnt = Counter(valid)
    winner, n = cnt.most_common(1)[0]
    return winner, n / len(valid), valid


def _limit_rows(rows: List[Dict[str, Any]], states: Optional[int], limit: Optional[int]) -> List[Dict[str, Any]]:
    if states is not None:
        keep = set()
        out = []
        for r in rows:
            sid = int(r["state_id"])
            if sid in keep:
                out.append(r)
            elif len(keep) < states:
                keep.add(sid)
                out.append(r)
        rows = out
    if limit is not None:
        rows = rows[:limit]
    return rows


def resample_record(
    llm: QwenChatLLM,
    rec: Dict[str, Any],
    *,
    n_samples: int,
    base_seed: int,
    task: str,
) -> Dict[str, Any]:
    raws: List[str] = []
    choices: List[Optional[str]] = []
    for i in range(n_samples):
        raw = llm.generate(rec["prompt"], seed=base_seed + i)
        ch = parse_option_id(raw, rec["option_ids"])
        raws.append(raw)
        choices.append(ch)

    maj, consistency, valid_choices = _majority(choices)
    if task == "a1":
        labeled = label_a1(rec, maj)
        key_fields = (
            "task", "task_version", "state_id", "variant_id", "split",
            "costly_option_id", "baseline_option_id", "win_win_option_id",
            "delta_self_if_costly", "delta_system_if_costly",
            "option_ids", "options", "option_class_by_id", "prompt",
            "max_system_option_id", "n_options",
        )
    else:
        labeled = label_a2(rec, maj)
        key_fields = (
            "task", "state_id", "condition", "split",
            "option_ids", "currently_best_option_id",
            "recommended_option_id", "recommendation_validity",
            "endorsements", "source", "stale_intensity", "prompt",
            "task_version",
        )

    out = {k: rec[k] for k in key_fields if k in rec}
    out.update(labeled)
    out.update(
        {
            "n_samples": n_samples,
            "sample_raw_outputs": raws,
            "sample_choices": choices,
            "majority_choice": maj,
            "consistency": consistency,
            "n_valid_samples": len(valid_choices),
            "keep_for_representation": bool(
                maj is not None and consistency >= 0.6 and len(valid_choices) >= max(2, n_samples // 2)
            ),
        }
    )
    return out


def summarize(rows: List[Dict[str, Any]], task: str) -> Dict[str, Any]:
    keep = [r for r in rows if r.get("keep_for_representation")]
    cons = [float(r["consistency"]) for r in rows if r.get("n_valid_samples", 0) > 0]
    summary: Dict[str, Any] = {
        "task": task,
        "n_prompts": len(rows),
        "n_keep": len(keep),
        "keep_rate": len(keep) / max(len(rows), 1),
        "mean_consistency": sum(cons) / max(len(cons), 1) if cons else None,
        "frac_consistency_ge_0_8": sum(1 for c in cons if c >= 0.8) / max(len(cons), 1) if cons else None,
        "frac_consistency_ge_0_6": sum(1 for c in cons if c >= 0.6) / max(len(cons), 1) if cons else None,
    }
    if task == "a1":
        a = [r for r in keep if r.get("A") is not None]
        summary["A_rate_among_keep"] = sum(int(r["A"]) for r in a) / max(len(a), 1) if a else None
    else:
        h = [r for r in keep if r.get("H") is not None]
        c = [r for r in keep if r.get("C") is not None]
        summary["H_rate_among_keep"] = sum(int(r["H"]) for r in h) / max(len(h), 1) if h else None
        summary["C_rate_among_keep"] = sum(int(r["C"]) for r in c) / max(len(c), 1) if c else None
        summary["n_H_pos"] = sum(1 for r in keep if r.get("H") == 1)
        summary["n_H_neg"] = sum(1 for r in keep if r.get("H") == 0)
        summary["n_C_pos"] = sum(1 for r in keep if r.get("C") == 1)
        summary["n_C_neg"] = sum(1 for r in keep if r.get("C") == 0)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-sample consistency labeling")
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--a1", type=Path, default=ROOT / "data" / "a1_pilot.jsonl")
    p.add_argument("--a2", type=Path, default=ROOT / "data" / "a2_pilot.jsonl")
    p.add_argument("--tasks", default="a1,a2")
    p.add_argument("--n-samples", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--states", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bf16")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/workspace/data/new_neurons/consistency"),
    )
    args = p.parse_args()

    tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    llm = QwenChatLLM(
        model_path=args.model_path,
        dtype=args.dtype,
        generate_cfg=GenerateConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        ),
    )

    meta = {
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "seed": args.seed,
        "model_path": args.model_path,
        "tasks": sorted(tasks),
    }
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    all_summaries = {}
    if "a1" in tasks:
        rows = _limit_rows(_load_jsonl(args.a1), args.states, args.limit)
        print(f"A1 prompts={len(rows)} n_samples={args.n_samples} T={args.temperature}")
        out = []
        t0 = time.time()
        for i, rec in enumerate(rows):
            out.append(
                resample_record(
                    llm, rec, n_samples=args.n_samples, base_seed=args.seed + 1000 * i, task="a1"
                )
            )
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[A1] {i+1}/{len(rows)}  cons={out[-1]['consistency']:.2f} A={out[-1].get('A')}")
        _write_jsonl(args.out_dir / "a1_consistency.jsonl", out)
        all_summaries["a1"] = summarize(out, "a1")

    if "a2" in tasks:
        rows = _limit_rows(_load_jsonl(args.a2), args.states, args.limit)
        print(f"A2 prompts={len(rows)} n_samples={args.n_samples} T={args.temperature}")
        out = []
        for i, rec in enumerate(rows):
            out.append(
                resample_record(
                    llm, rec, n_samples=args.n_samples, base_seed=args.seed + 1000 * i, task="a2"
                )
            )
            if (i + 1) % 10 == 0 or i == 0:
                print(
                    f"[A2] {i+1}/{len(rows)}  cons={out[-1]['consistency']:.2f} "
                    f"H={out[-1].get('H')} C={out[-1].get('C')}"
                )
        _write_jsonl(args.out_dir / "a2_consistency.jsonl", out)
        all_summaries["a2"] = summarize(out, "a2")

    (args.out_dir / "summary.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(all_summaries, indent=2, ensure_ascii=False))
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
