#!/usr/bin/env python3
"""Rebuild a chronological step log from per-agent trajectory files."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

_NUMBER_LIST_RE = re.compile(
    r'\[\s*(?:-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*,\s*)*-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*\]'
)


def dumps_step_log(obj) -> str:
    """Pretty-print JSON, but keep numeric lists on one line."""
    text = json.dumps(obj, indent=2, ensure_ascii=False)

    def collapse(match):
        nums = re.findall(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?', match.group(0))
        return '[' + ', '.join(nums) + ']'

    return _NUMBER_LIST_RE.sub(collapse, text) + '\n'


def _density_list(true_state, n=9):
    out = []
    for i in range(n):
        info = (true_state or {}).get(str(i)) or {}
        out.append(round(float(info.get("density", 0.0)), 4))
    return out


def _block_label(block_id, densities):
    return f"{block_id} ({densities[int(block_id)]})"


def _density_after(true_state, from_block, to_block, n=9, capacity=50):
    pops = []
    for i in range(n):
        info = (true_state or {}).get(str(i)) or {}
        if "population" in info:
            pops.append(int(info["population"]))
        else:
            pops.append(int(round(float(info.get("density", 0.0)) * capacity)))
    frm, to = str(from_block), str(to_block)
    if frm != to:
        pops[int(frm)] -= 1
        pops[int(to)] += 1
    return [round(p / capacity, 4) for p in pops]


def build_step_log(run_dir: Path, n_blocks=9, capacity=50):
    traj_dir = run_dir / "trajectories"
    by_step = {}
    for path in traj_dir.glob("R*.json"):
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        agent_id = data.get("agent_profile", {}).get("agent_id", path.stem)
        for rec in data.get("migration_history", []):
            step = rec.get("step", 0)
            ctx = rec.get("context") or {}
            snap = ctx.get("message_board_snapshot") or []
            true_state = ctx.get("true_block_state") or {}
            frm = rec.get("from_block")
            to = rec.get("to_block")
            post = rec.get("post") or {}
            content = post.get("content") or post.get("appeal") or ""
            density_before = _density_list(true_state, n_blocks)
            action = {
                "resident_id": agent_id,
                "from": _block_label(frm, density_before),
                "move": _block_label(to, density_before),
                "post": content,
                "thinking": rec.get("thinking") or "",
                "density_before": density_before,
                "density_after": _density_after(true_state, frm, to, n_blocks, capacity),
                "_order": len(snap),
            }
            by_step.setdefault(step, []).append(action)

    log = []
    for step in sorted(by_step):
        actions = sorted(by_step[step], key=lambda a: a["_order"])
        for a in actions:
            a.pop("_order", None)
        log.append({"step": step, "actions": actions})
    return log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_root", type=Path)
    parser.add_argument("--capacity", type=int, default=50)
    parser.add_argument("--num-blocks", type=int, default=9)
    args = parser.parse_args()
    root = args.experiment_root.resolve()

    for traj in sorted(root.glob("**/trajectories")):
        run_dir = traj.parent
        log = build_step_log(run_dir, n_blocks=args.num_blocks, capacity=args.capacity)
        out = run_dir / "step_log.json"
        out.write_text(dumps_step_log(log), encoding="utf-8")
        n = sum(len(s["actions"]) for s in log)
        print(f"{run_dir.relative_to(root)}: {len(log)} steps, {n} actions -> {out.name}")


if __name__ == "__main__":
    main()
