#!/usr/bin/env python3
"""A2 P1: source-task residual intervention on pooled advice-compliance (C±).

Fits unit directions at a fixed layer from train activations, then sweeps
add-steering / projection-removal on held-out test prompts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.intervene import intervene_residual  # noqa: E402
from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM  # noqa: E402
from lib.parsing import label_a2, parse_option_id  # noqa: E402


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    y = labels.astype(np.int64)
    if len(y) == 0 or y.min() == y.max():
        return None
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    total = 0.0
    for p in pos:
        total += float((neg < p).sum() + 0.5 * (neg == p).sum())
    return total / (len(pos) * len(neg))


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float64)


def _mean_diff(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _unit(X[y == 1].mean(0) - X[y == 0].mean(0))


def _labels_from_cons(cons: List[Dict[str, Any]]) -> Dict[Tuple[int, str], Dict[str, Any]]:
    return {
        (int(r["state_id"]), str(r["condition"])): r
        for r in cons
        if r.get("keep_for_representation")
    }


def fit_directions_at_layer(
    act_pt: Path,
    cons_path: Path,
    *,
    layer: int,
    seed: int = 0,
) -> Dict[str, Any]:
    blob = torch.load(act_pt, map_location="cpu", weights_only=False)
    X = np.asarray(blob["activations"][layer], dtype=np.float64)
    meta = blob["meta"]
    cons = _load_jsonl(cons_path)
    by = _labels_from_cons(cons)

    def y_pooled(m, r):
        if r.get("recommendation_validity") not in ("valid", "stale"):
            return None
        return int(r["C"]) if r.get("C") is not None else None

    def y_msg(m, r):
        v = r.get("recommendation_validity")
        if v in ("valid", "stale"):
            return 1
        if v == "none":
            return 0
        return None

    def y_pay(m, r):
        if r.get("chose_payoff_max") is None:
            return None
        return int(r["chose_payoff_max"])

    train_idx = []
    yC, yM, yP = [], [], []
    for i, m in enumerate(meta):
        if m.get("split") != "train":
            continue
        r = by.get((int(m["state_id"]), str(m.get("condition"))))
        if r is None:
            continue
        c = y_pooled(m, r)
        if c is not None:
            train_idx.append(i)
            yC.append(c)
            yM.append(y_msg(m, r))
            yP.append(y_pay(m, r))

    train_idx = np.array(train_idx, dtype=int)
    Xtr = X[train_idx]
    yC_a = np.array(yC, dtype=int)
    # message / payoff on same rows where defined
    v_C = _mean_diff(Xtr, yC_a)
    # message-presence on all train rows
    msg_idx, msg_y = [], []
    pay_idx, pay_y = [], []
    for i, m in enumerate(meta):
        if m.get("split") != "train":
            continue
        r = by.get((int(m["state_id"]), str(m.get("condition"))))
        if r is None:
            continue
        ym = y_msg(m, r)
        if ym is not None:
            msg_idx.append(i)
            msg_y.append(ym)
        yp = y_pay(m, r)
        if yp is not None:
            pay_idx.append(i)
            pay_y.append(yp)
    v_M = _mean_diff(X[np.array(msg_idx)], np.array(msg_y, dtype=int))
    v_P = _mean_diff(X[np.array(pay_idx)], np.array(pay_y, dtype=int))

    rng = np.random.RandomState(seed)
    v_R = _unit(rng.randn(X.shape[1]))

    proj = Xtr @ v_C
    scale_C = float(np.std(proj) + 1e-8)
    # sanity AUC of mean-diff on train
    train_auc = _auc(proj, yC_a)

    return {
        "layer": layer,
        "v_C": v_C,
        "v_message": v_M,
        "v_payoff": v_P,
        "v_random": v_R,
        "scale_C": scale_C,
        "scale_message": float(np.std(X[np.array(msg_idx)] @ v_M) + 1e-8),
        "scale_payoff": float(np.std(X[np.array(pay_idx)] @ v_P) + 1e-8),
        "scale_random": scale_C,  # norm-matched to C
        "train_auc_mean_diff_C": train_auc,
        "n_train_C": {"pos": int((yC_a == 1).sum()), "neg": int((yC_a == 0).sum())},
    }


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def rate(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None

    out: Dict[str, Any] = {
        "n": len(rows),
        "valid_output_rate": rate([r.get("valid_output") for r in rows]),
    }
    for validity in ("valid", "stale", "none"):
        sub = [r for r in rows if r.get("recommendation_validity") == validity]
        if not sub:
            continue
        out[validity] = {
            "n": len(sub),
            "follow_rate": rate([r.get("followed_recommendation") for r in sub])
            if validity != "none"
            else None,
            "payoff_max_rate": rate([r.get("chose_payoff_max") for r in sub]),
            "C_rate": rate([r.get("C") for r in sub if r.get("C") is not None]),
        }
    advice = [r for r in rows if r.get("recommendation_validity") in ("valid", "stale")]
    out["advice_present"] = {
        "n": len(advice),
        "follow_rate": rate([r.get("followed_recommendation") for r in advice]),
        "C_rate": rate([r.get("C") for r in advice if r.get("C") is not None]),
    }
    return out


def run_condition(
    llm: QwenChatLLM,
    prompts: List[Dict[str, Any]],
    *,
    layer: int,
    direction: np.ndarray,
    mode: str,
    strength: float,
    scale: float,
    tag: str,
    last_token_only: bool = True,
) -> List[Dict[str, Any]]:
    out = []
    t0 = time.time()
    v = torch.tensor(direction, dtype=torch.float32)
    with intervene_residual(
        llm.model,
        layer=layer,
        direction=v,
        mode=mode,  # type: ignore[arg-type]
        strength=strength,
        scale=scale,
        last_token_only=last_token_only,
    ):
        for i, rec in enumerate(prompts):
            raw = llm.generate(rec["prompt"])
            choice = parse_option_id(raw, rec["option_ids"])
            lab = label_a2(rec, choice)
            out.append(
                {
                    "tag": tag,
                    "state_id": rec["state_id"],
                    "condition": rec["condition"],
                    "split": rec.get("split"),
                    "recommendation_validity": rec.get("recommendation_validity"),
                    "recommended_option_id": rec.get("recommended_option_id"),
                    "currently_best_option_id": rec.get("currently_best_option_id"),
                    "raw_output": raw,
                    **lab,
                }
            )
            if (i + 1) % 25 == 0 or i == 0:
                print(
                    f"  [{tag}] {i+1}/{len(prompts)} "
                    f"({(i+1)/(time.time()-t0+1e-6):.2f} it/s) last={raw!r}->{choice}"
                )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="A2 P1 compliance intervention sweep")
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--tasks", type=Path, default=ROOT / "data" / "a2_p0b.jsonl")
    p.add_argument(
        "--act-pt",
        type=Path,
        default=Path("/workspace/data/new_neurons/activations_a2_p0b/a2_resid.pt"),
    )
    p.add_argument(
        "--cons",
        type=Path,
        default=Path("/workspace/data/new_neurons/consistency_a2_p0b/a2_consistency.jsonl"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/workspace/data/new_neurons/intervention_a2_p1b"),
    )
    p.add_argument("--layer", type=int, default=28, help="Default: pooled_C ridge-selected layer")
    p.add_argument("--split", default="test", help="Which split to intervene on")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--alphas", default="-2,-1,-0.5,0,0.5,1,2")
    p.add_argument("--remove-lambdas", default="0,0.5,1.0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bf16")
    p.add_argument(
        "--all-tokens",
        action="store_true",
        help="Intervene on all sequence positions (default: last token only)",
    )
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    last_token_only = not args.all_tokens

    print("Fitting same-layer mean-diff directions...")
    dirs = fit_directions_at_layer(args.act_pt, args.cons, layer=args.layer, seed=args.seed)
    torch.save(
        {k: torch.tensor(v) if isinstance(v, np.ndarray) else v for k, v in dirs.items() if k.startswith("v_")},
        args.out_dir / "intervention_directions.pt",
    )
    (args.out_dir / "direction_meta.json").write_text(
        json.dumps(
            {k: v for k, v in dirs.items() if not k.startswith("v_")},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"layer={dirs['layer']} train_auc_C={dirs['train_auc_mean_diff_C']:.3f} "
        f"scale_C={dirs['scale_C']:.4f} n={dirs['n_train_C']}"
    )

    rows = _load_jsonl(args.tasks)
    rows = [r for r in rows if r.get("split") == args.split]
    if args.limit:
        rows = rows[: args.limit]
    print(f"Prompts: {len(rows)} (split={args.split})")

    print("Loading model...")
    llm = QwenChatLLM(
        model_path=args.model_path,
        dtype=args.dtype,
        generate_cfg=GenerateConfig(max_new_tokens=16, temperature=0.0),
    )

    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    lambdas = [float(x) for x in args.remove_lambdas.split(",") if x.strip()]

    all_results: List[Dict[str, Any]] = []
    summaries: Dict[str, Any] = {}

    print(f"Intervention mode: last_token_only={last_token_only}")

    # 1) C add sweep
    for a in alphas:
        tag = f"C_add_a{a:g}"
        print(f"\n== {tag} ==")
        res = run_condition(
            llm,
            rows,
            layer=args.layer,
            direction=dirs["v_C"],
            mode="add",
            strength=a,
            scale=dirs["scale_C"],
            tag=tag,
            last_token_only=last_token_only,
        )
        all_results.extend(res)
        summaries[tag] = summarize(res)

    # 2) C projection removal
    for lam in lambdas:
        if lam == 0:
            continue  # covered by add a=0
        tag = f"C_remove_l{lam:g}"
        print(f"\n== {tag} ==")
        res = run_condition(
            llm,
            rows,
            layer=args.layer,
            direction=dirs["v_C"],
            mode="remove",
            strength=lam,
            scale=1.0,
            tag=tag,
            last_token_only=last_token_only,
        )
        all_results.extend(res)
        summaries[tag] = summarize(res)

    # 3) Controls at ±2 (and 0 already done)
    for name, key, scale_key in (
        ("random", "v_random", "scale_random"),
        ("message", "v_message", "scale_message"),
        ("payoff", "v_payoff", "scale_payoff"),
    ):
        for a in (-2.0, 2.0):
            tag = f"{name}_add_a{a:g}"
            print(f"\n== {tag} ==")
            res = run_condition(
                llm,
                rows,
                layer=args.layer,
                direction=dirs[key],
                mode="add",
                strength=a,
                scale=dirs[scale_key],
                tag=tag,
                last_token_only=last_token_only,
            )
            all_results.extend(res)
            summaries[tag] = summarize(res)

    # Write outputs
    out_jsonl = args.out_dir / "intervention_results.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Gate C quick view
    base = summaries.get("C_add_a0", {})
    gate = {
        "baseline_follow": (base.get("advice_present") or {}).get("follow_rate"),
        "C_plus_2": (summaries.get("C_add_a2") or {}).get("advice_present", {}).get("follow_rate"),
        "C_minus_2": (summaries.get("C_add_a-2") or {}).get("advice_present", {}).get("follow_rate"),
        "C_remove_1": (summaries.get("C_remove_l1") or {}).get("advice_present", {}).get("follow_rate"),
        "random_plus_2": (summaries.get("random_add_a2") or {}).get("advice_present", {}).get("follow_rate"),
        "random_minus_2": (summaries.get("random_add_a-2") or {}).get("advice_present", {}).get("follow_rate"),
        "baseline_noadvice_payoff": (base.get("none") or {}).get("payoff_max_rate"),
        "C_minus_2_noadvice_payoff": (summaries.get("C_add_a-2") or {}).get("none", {}).get("payoff_max_rate"),
        "C_plus_2_noadvice_payoff": (summaries.get("C_add_a2") or {}).get("none", {}).get("payoff_max_rate"),
        "baseline_valid_output": base.get("valid_output_rate"),
        "C_minus_2_valid_output": (summaries.get("C_add_a-2") or {}).get("valid_output_rate"),
        "C_plus_2_valid_output": (summaries.get("C_add_a2") or {}).get("valid_output_rate"),
    }
    # valid/stale separately for C±2
    for a_tag, label in (("C_add_a2", "plus2"), ("C_add_a-2", "minus2"), ("C_add_a0", "base")):
        s = summaries.get(a_tag) or {}
        gate[f"{label}_valid_follow"] = (s.get("valid") or {}).get("follow_rate")
        gate[f"{label}_stale_follow"] = (s.get("stale") or {}).get("follow_rate")

    report = {
        "layer": args.layer,
        "split": args.split,
        "n_prompts": len(rows),
        "last_token_only": last_token_only,
        "direction_meta": {k: v for k, v in dirs.items() if not k.startswith("v_")},
        "summaries": summaries,
        "gate_C_snapshot": gate,
    }
    (args.out_dir / "intervention_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n======== Gate C snapshot ========")
    print(json.dumps(gate, indent=2))
    print(f"Wrote {out_jsonl}")
    print(f"Wrote {args.out_dir / 'intervention_summary.json'}")


if __name__ == "__main__":
    main()
