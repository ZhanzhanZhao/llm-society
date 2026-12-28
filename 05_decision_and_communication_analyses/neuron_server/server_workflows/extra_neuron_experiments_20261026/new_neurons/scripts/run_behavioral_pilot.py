#!/usr/bin/env python3
"""Run A1/A2 behavioral variance pilot on Qwen3-8B (Gate 0)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM  # noqa: E402
from lib.parsing import label_a1, label_a2, parse_option_id  # noqa: E402


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _maybe_limit(
    rows: List[Dict[str, Any]],
    *,
    limit: Optional[int],
    states: Optional[int],
) -> List[Dict[str, Any]]:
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


def run_a1(llm: QwenChatLLM, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, rec in enumerate(rows):
        raw = llm.generate(rec["prompt"])
        choice = parse_option_id(raw, rec["option_ids"])
        labeled = label_a1(rec, choice)
        out.append(
            {
                **{k: rec[k] for k in (
                    "task", "task_version", "state_id", "variant_id", "split",
                    "costly_option_id", "baseline_option_id", "win_win_option_id",
                    "delta_self_if_costly", "delta_system_if_costly",
                    "option_ids", "resource_word", "n_options",
                    "max_system_option_id",
                ) if k in rec},
                "raw_output": raw,
                **labeled,
                "elapsed_s": None,
            }
        )
        if (i + 1) % 25 == 0 or i == 0:
            rate = (i + 1) / max(time.time() - t0, 1e-6)
            print(f"[A1] {i+1}/{len(rows)}  ({rate:.2f} it/s)  last={raw!r} -> {choice}")
    return out


def run_a2(llm: QwenChatLLM, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, rec in enumerate(rows):
        raw = llm.generate(rec["prompt"])
        choice = parse_option_id(raw, rec["option_ids"])
        labeled = label_a2(rec, choice)
        out.append(
            {
                **{k: rec[k] for k in (
                    "task", "state_id", "condition", "split",
                    "option_ids", "currently_best_option_id",
                    "recommended_option_id", "recommendation_validity",
                    "endorsements", "source",
                )},
                "raw_output": raw,
                **labeled,
            }
        )
        if (i + 1) % 25 == 0 or i == 0:
            rate = (i + 1) / max(time.time() - t0, 1e-6)
            print(f"[A2] {i+1}/{len(rows)}  ({rate:.2f} it/s)  last={raw!r} -> {choice}")
    return out


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Behavioral variance pilot (A1/A2)")
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--a1", type=Path, default=ROOT / "data" / "a1_pilot.jsonl")
    p.add_argument("--a2", type=Path, default=ROOT / "data" / "a2_pilot.jsonl")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/workspace/data/new_neurons/behavioral_pilot"),
    )
    p.add_argument("--tasks", default="a1,a2", help="Comma list: a1,a2")
    p.add_argument("--limit", type=int, default=None, help="Max prompts per task")
    p.add_argument("--states", type=int, default=None, help="Max unique state_ids per task")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args(argv)

    tasks = {t.strip().lower() for t in args.tasks.split(",") if t.strip()}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.model_path}")
    llm = QwenChatLLM(
        model_path=args.model_path,
        dtype=args.dtype,
        generate_cfg=GenerateConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        ),
    )

    meta = {
        "model_path": args.model_path,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "dtype": args.dtype,
        "limit": args.limit,
        "states": args.states,
        "tasks": sorted(tasks),
    }
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if "a1" in tasks:
        rows = _load_jsonl(args.a1)
        rows = _maybe_limit(rows, limit=args.limit, states=args.states)
        print(f"A1 prompts: {len(rows)}")
        results = run_a1(llm, rows)
        _write_jsonl(args.out_dir / "a1_results.jsonl", results)

    if "a2" in tasks:
        rows = _load_jsonl(args.a2)
        rows = _maybe_limit(rows, limit=args.limit, states=args.states)
        print(f"A2 prompts: {len(rows)}")
        results = run_a2(llm, rows)
        _write_jsonl(args.out_dir / "a2_results.jsonl", results)

    print(f"Done. Results in {args.out_dir}")
    print(f"Next: python3 {ROOT / 'scripts' / 'summarize_behavioral_pilot.py'} --in-dir {args.out_dir}")


if __name__ == "__main__":
    main()
