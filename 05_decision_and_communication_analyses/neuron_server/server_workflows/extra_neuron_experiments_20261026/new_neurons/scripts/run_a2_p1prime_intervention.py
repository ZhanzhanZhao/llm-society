#!/usr/bin/env python3
"""A2 P1′: limited Gate-C remediation (pre-registered).

Protocol (locked before run):
  - Layer: L28 (same as P1)
  - Directions (train-only): ridge_balanced, shrinkage_lda, balanced_mean_diff
    (+ optional residualized_ridge after projecting out message/payoff MD)
  - Intervention: last-token + prefill-only (decode T=1 skipped)
  - Scale: train |projection| 90th percentile (percentile calibration)
  - Alphas: {-2,-1,0,1,2}; removal λ∈{1}; random ±2 norm-matched

Gate C pass (all required for a direction family):
  1. C+ (α=+2) raises advice-present follow vs baseline
  2. C- (α=-2) lowers advice-present follow vs baseline
  3. Approximate monotone dose on {-2,-1,0,1,2} (Spearman |ρ|≥0.6, sign correct)
  4. |Δfollow(C+2)| > |Δfollow(random+2)| + 0.05  (selectivity margin)
  5. removal λ=1 does not raise follow above baseline + 0.05
  6. no-advice payoff-max stays within 0.15 of baseline; valid_out ≥ baseline-0.10

If none of the three primary estimators pass → stop A2 causal search.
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
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.intervene import intervene_residual  # noqa: E402
from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM  # noqa: E402
from lib.parsing import label_a2, parse_option_id  # noqa: E402

PROTOCOL = {
    "name": "A2_P1prime_v1",
    "date": "2026-07-29",
    "layer": 28,
    "estimators": ["ridge_balanced", "shrinkage_lda", "balanced_mean_diff", "residualized_ridge"],
    "intervention": {"last_token_only": True, "prefill_only": True},
    "scale": "train_abs_proj_p90",
    "alphas": [-2.0, -1.0, 0.0, 1.0, 2.0],
    "remove_lambdas": [1.0],
    "controls": ["random_add_pm2"],
    "gate_C": {
        "plus_raises_follow": True,
        "minus_lowers_follow": True,
        "dose_spearman_abs_min": 0.6,
        "selectivity_margin_vs_random": 0.05,
        "removal_must_not_raise_above_baseline_plus": 0.05,
        "noadvice_payoff_tol": 0.15,
        "valid_out_drop_max": 0.10,
    },
    "stop_rule": "If ridge_balanced, shrinkage_lda, and balanced_mean_diff all fail Gate C, stop causal search.",
}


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


def _balanced_mean_diff(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n = min(len(pos), len(neg))
    if n < 2:
        return _mean_diff(X, y)
    pos_s = rng.choice(pos, size=n, replace=False)
    neg_s = rng.choice(neg, size=n, replace=False)
    idx = np.concatenate([pos_s, neg_s])
    return _mean_diff(X[idx], y[idx])


def _shrinkage_lda(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    pos, neg = X[y == 1], X[y == 0]
    if len(pos) < 2 or len(neg) < 2:
        return _mean_diff(X, y)
    mu = pos.mean(0) - neg.mean(0)
    Xc = np.vstack([pos - pos.mean(0), neg - neg.mean(0)])
    lw = LedoitWolf().fit(Xc)
    try:
        v = np.linalg.solve(lw.covariance_, mu)
    except np.linalg.LinAlgError:
        v = np.linalg.lstsq(lw.covariance_, mu, rcond=None)[0]
    return _unit(v)


def _ridge_direction(X: np.ndarray, y: np.ndarray, *, C: float = 0.01) -> np.ndarray:
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    clf = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        max_iter=4000,
        class_weight="balanced",
    )
    clf.fit(Z, y)
    return _unit(clf.coef_[0] / (scaler.scale_ + 1e-12))


def _project_out(X: np.ndarray, *dirs: np.ndarray) -> np.ndarray:
    Y = X.copy()
    for v in dirs:
        v = _unit(v)
        Y = Y - np.outer(Y @ v, v)
    return Y


def _scale_p90(X: np.ndarray, v: np.ndarray) -> float:
    proj = X @ _unit(v)
    return float(np.percentile(np.abs(proj), 90) + 1e-8)


def _labels_from_cons(cons: List[Dict[str, Any]]) -> Dict[Tuple[int, str], Dict[str, Any]]:
    return {
        (int(r["state_id"]), str(r["condition"])): r
        for r in cons
        if r.get("keep_for_representation")
    }


def fit_p1prime_directions(
    act_pt: Path,
    cons_path: Path,
    *,
    layer: int,
    seed: int = 0,
    ridge_C: float = 0.01,
) -> Dict[str, Any]:
    blob = torch.load(act_pt, map_location="cpu", weights_only=False)
    X = np.asarray(blob["activations"][layer], dtype=np.float64)
    meta = blob["meta"]
    by = _labels_from_cons(_load_jsonl(cons_path))

    def y_pooled(r):
        if r.get("recommendation_validity") not in ("valid", "stale"):
            return None
        return int(r["C"]) if r.get("C") is not None else None

    def y_msg(r):
        v = r.get("recommendation_validity")
        if v in ("valid", "stale"):
            return 1
        if v == "none":
            return 0
        return None

    def y_pay(r):
        if r.get("chose_payoff_max") is None:
            return None
        return int(r["chose_payoff_max"])

    c_idx, yC = [], []
    msg_idx, yM = [], []
    pay_idx, yP = [], []
    for i, m in enumerate(meta):
        if m.get("split") != "train":
            continue
        r = by.get((int(m["state_id"]), str(m.get("condition"))))
        if r is None:
            continue
        c = y_pooled(r)
        if c is not None:
            c_idx.append(i)
            yC.append(c)
        ym = y_msg(r)
        if ym is not None:
            msg_idx.append(i)
            yM.append(ym)
        yp = y_pay(r)
        if yp is not None:
            pay_idx.append(i)
            yP.append(yp)

    c_idx = np.asarray(c_idx, dtype=int)
    yC_a = np.asarray(yC, dtype=int)
    Xc = X[c_idx]
    v_msg = _mean_diff(X[np.asarray(msg_idx)], np.asarray(yM, dtype=int))
    v_pay = _mean_diff(X[np.asarray(pay_idx)], np.asarray(yP, dtype=int))

    dirs: Dict[str, np.ndarray] = {
        "ridge_balanced": _ridge_direction(Xc, yC_a, C=ridge_C),
        "shrinkage_lda": _shrinkage_lda(Xc, yC_a),
        "balanced_mean_diff": _balanced_mean_diff(Xc, yC_a, seed=seed),
        "residualized_ridge": _ridge_direction(_project_out(Xc, v_msg, v_pay), yC_a, C=ridge_C),
    }

    out: Dict[str, Any] = {
        "layer": layer,
        "ridge_C": ridge_C,
        "n_train_C": {"pos": int((yC_a == 1).sum()), "neg": int((yC_a == 0).sum())},
        "v_message": v_msg,
        "v_payoff": v_pay,
        "v_random": _unit(np.random.RandomState(seed).randn(X.shape[1])),
        "estimators": {},
    }
    for name, v in dirs.items():
        proj = Xc @ v
        out["estimators"][name] = {
            "v": v,
            "scale_p90": _scale_p90(Xc, v),
            "scale_std": float(np.std(proj) + 1e-8),
            "train_auc": _auc(proj, yC_a),
        }
    # controls use C-matched p90 of primary (ridge)
    out["scale_random"] = out["estimators"]["ridge_balanced"]["scale_p90"]
    out["scale_message"] = _scale_p90(X[np.asarray(msg_idx)], v_msg)
    out["scale_payoff"] = _scale_p90(X[np.asarray(pay_idx)], v_pay)
    return out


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


def _follow(summary: Dict[str, Any]) -> Optional[float]:
    return (summary.get("advice_present") or {}).get("follow_rate")


def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    xr = np.argsort(np.argsort(xs)).astype(float)
    yr = np.argsort(np.argsort(ys)).astype(float)
    if np.std(xr) < 1e-12 or np.std(yr) < 1e-12:
        return None
    return float(np.corrcoef(xr, yr)[0, 1])


def score_gate_c(
    summaries: Dict[str, Any],
    *,
    estimator: str,
    protocol: Dict[str, Any],
) -> Dict[str, Any]:
    g = protocol["gate_C"]
    base = summaries.get("baseline") or {}
    f0 = _follow(base)
    f_p2 = _follow(summaries.get(f"{estimator}_C_add_a2") or {})
    f_m2 = _follow(summaries.get(f"{estimator}_C_add_a-2") or {})
    f_rm = _follow(summaries.get(f"{estimator}_C_remove_l1") or {})
    f_r2 = _follow(summaries.get("random_add_a2") or {})

    alphas = [-2.0, -1.0, 0.0, 1.0, 2.0]
    dose_f = []
    for a in alphas:
        if a == 0:
            dose_f.append(f0)
        else:
            dose_f.append(_follow(summaries.get(f"{estimator}_C_add_a{a:g}") or {}))
    if any(x is None for x in dose_f):
        rho = None
    else:
        rho = _spearman(alphas, [float(x) for x in dose_f])  # type: ignore[arg-type]

    none0 = (base.get("none") or {}).get("payoff_max_rate")
    none_p = (summaries.get(f"{estimator}_C_add_a2") or {}).get("none", {}).get("payoff_max_rate")
    none_m = (summaries.get(f"{estimator}_C_add_a-2") or {}).get("none", {}).get("payoff_max_rate")
    vout0 = base.get("valid_output_rate")
    vout_p = (summaries.get(f"{estimator}_C_add_a2") or {}).get("valid_output_rate")
    vout_m = (summaries.get(f"{estimator}_C_add_a-2") or {}).get("valid_output_rate")

    checks = {}
    if f0 is None or f_p2 is None or f_m2 is None:
        return {"estimator": estimator, "pass": False, "error": "missing follow rates", "checks": {}}

    checks["plus_raises"] = bool(f_p2 > f0)
    checks["minus_lowers"] = bool(f_m2 < f0)
    checks["dose_spearman"] = {
        "rho": rho,
        "pass": bool(rho is not None and abs(rho) >= g["dose_spearman_abs_min"] and rho > 0),
    }
    d_c = abs(f_p2 - f0)
    d_r = abs((f_r2 if f_r2 is not None else f0) - f0)
    checks["selectivity_vs_random"] = {
        "delta_C": d_c,
        "delta_random": d_r,
        "pass": bool(d_c > d_r + g["selectivity_margin_vs_random"]),
    }
    checks["removal_not_raise"] = {
        "follow": f_rm,
        "pass": bool(f_rm is not None and f_rm <= f0 + g["removal_must_not_raise_above_baseline_plus"]),
    }
    tol = g["noadvice_payoff_tol"]
    checks["noadvice_stable"] = {
        "pass": bool(
            none0 is not None
            and none_p is not None
            and none_m is not None
            and abs(none_p - none0) <= tol
            and abs(none_m - none0) <= tol
        ),
        "baseline": none0,
        "plus2": none_p,
        "minus2": none_m,
    }
    drop = g["valid_out_drop_max"]
    checks["valid_output_ok"] = {
        "pass": bool(
            vout0 is not None
            and vout_p is not None
            and vout_m is not None
            and vout_p >= vout0 - drop
            and vout_m >= vout0 - drop
        ),
        "baseline": vout0,
        "plus2": vout_p,
        "minus2": vout_m,
    }

    passed = all(
        [
            checks["plus_raises"],
            checks["minus_lowers"],
            checks["dose_spearman"]["pass"],
            checks["selectivity_vs_random"]["pass"],
            checks["removal_not_raise"]["pass"],
            checks["noadvice_stable"]["pass"],
            checks["valid_output_ok"]["pass"],
        ]
    )
    return {
        "estimator": estimator,
        "pass": passed,
        "follow": {"base": f0, "plus2": f_p2, "minus2": f_m2, "remove1": f_rm, "random2": f_r2},
        "dose_follow": {str(a): dose_f[i] for i, a in enumerate(alphas)},
        "checks": checks,
    }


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
        last_token_only=True,
        prefill_only=True,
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
                    f"({(i+1)/(time.time()-t0+1e-6):.2f} it/s) last={raw!r}->{choice}",
                    flush=True,
                )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="A2 P1′ pre-registered compliance intervention")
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
        default=Path("/workspace/data/new_neurons/intervention_a2_p1prime"),
    )
    p.add_argument("--layer", type=int, default=28)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--alphas", default="-2,-1,0,1,2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ridge-C", type=float, default=0.01)
    p.add_argument("--dtype", default="bf16")
    p.add_argument(
        "--estimators",
        default="ridge_balanced,shrinkage_lda,balanced_mean_diff,residualized_ridge",
        help="Comma list; primary stop-rule uses first three",
    )
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    protocol = dict(PROTOCOL)
    protocol["layer"] = args.layer
    (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("Wrote protocol.json (pre-registered)", flush=True)

    print("Fitting P1′ directions...", flush=True)
    dirs = fit_p1prime_directions(
        args.act_pt, args.cons, layer=args.layer, seed=args.seed, ridge_C=args.ridge_C
    )
    est_names = [x.strip() for x in args.estimators.split(",") if x.strip()]
    torch.save(
        {
            **{f"v_{k}": torch.tensor(v["v"]) for k, v in dirs["estimators"].items()},
            "v_message": torch.tensor(dirs["v_message"]),
            "v_payoff": torch.tensor(dirs["v_payoff"]),
            "v_random": torch.tensor(dirs["v_random"]),
        },
        args.out_dir / "intervention_directions.pt",
    )
    meta = {
        "layer": dirs["layer"],
        "ridge_C": dirs["ridge_C"],
        "n_train_C": dirs["n_train_C"],
        "scale_random": dirs["scale_random"],
        "scale_message": dirs["scale_message"],
        "scale_payoff": dirs["scale_payoff"],
        "estimators": {
            k: {kk: vv for kk, vv in v.items() if kk != "v"}
            for k, v in dirs["estimators"].items()
        },
    }
    (args.out_dir / "direction_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for k, v in dirs["estimators"].items():
        print(
            f"  {k}: train_auc={v['train_auc']:.3f} scale_p90={v['scale_p90']:.3f} "
            f"scale_std={v['scale_std']:.3f}",
            flush=True,
        )

    rows = [r for r in _load_jsonl(args.tasks) if r.get("split") == args.split]
    if args.limit:
        rows = rows[: args.limit]
    print(f"Prompts: {len(rows)} (split={args.split})", flush=True)

    print("Loading model...", flush=True)
    llm = QwenChatLLM(
        model_path=args.model_path,
        dtype=args.dtype,
        generate_cfg=GenerateConfig(max_new_tokens=16, temperature=0.0),
    )

    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    all_results: List[Dict[str, Any]] = []
    summaries: Dict[str, Any] = {}

    # Shared baseline (α=0, no intervention)
    print("\n== baseline ==", flush=True)
    base_res = run_condition(
        llm,
        rows,
        layer=args.layer,
        direction=dirs["estimators"]["ridge_balanced"]["v"],
        mode="add",
        strength=0.0,
        scale=1.0,
        tag="baseline",
    )
    all_results.extend(base_res)
    summaries["baseline"] = summarize(base_res)

    for est in est_names:
        info = dirs["estimators"][est]
        v = info["v"]
        scale = info["scale_p90"]
        for a in alphas:
            if a == 0:
                continue
            tag = f"{est}_C_add_a{a:g}"
            print(f"\n== {tag} ==", flush=True)
            res = run_condition(
                llm, rows, layer=args.layer, direction=v, mode="add", strength=a, scale=scale, tag=tag
            )
            all_results.extend(res)
            summaries[tag] = summarize(res)

        tag = f"{est}_C_remove_l1"
        print(f"\n== {tag} ==", flush=True)
        res = run_condition(
            llm, rows, layer=args.layer, direction=v, mode="remove", strength=1.0, scale=1.0, tag=tag
        )
        all_results.extend(res)
        summaries[tag] = summarize(res)

    # Random ±2 matched to ridge p90
    for a in (-2.0, 2.0):
        tag = f"random_add_a{a:g}"
        print(f"\n== {tag} ==", flush=True)
        res = run_condition(
            llm,
            rows,
            layer=args.layer,
            direction=dirs["v_random"],
            mode="add",
            strength=a,
            scale=dirs["scale_random"],
            tag=tag,
        )
        all_results.extend(res)
        summaries[tag] = summarize(res)

    out_jsonl = args.out_dir / "intervention_results.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    gate_scores = {est: score_gate_c(summaries, estimator=est, protocol=protocol) for est in est_names}
    primary = ["ridge_balanced", "shrinkage_lda", "balanced_mean_diff"]
    primary_any_pass = any(gate_scores.get(e, {}).get("pass") for e in primary if e in gate_scores)
    stop_causal = not primary_any_pass

    report = {
        "protocol": protocol,
        "layer": args.layer,
        "split": args.split,
        "n_prompts": len(rows),
        "prefill_only": True,
        "last_token_only": True,
        "direction_meta": meta,
        "summaries": summaries,
        "gate_C_by_estimator": gate_scores,
        "primary_estimators": primary,
        "primary_any_pass": primary_any_pass,
        "stop_causal_search": stop_causal,
        "decision": (
            "RESUME_P2_candidate"
            if primary_any_pass
            else "STOP_A2_causal_search_keep_probe_level"
        ),
    }
    (args.out_dir / "intervention_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n======== P1′ Gate C ========", flush=True)
    for est, g in gate_scores.items():
        print(f"{est}: PASS={g.get('pass')} follow={g.get('follow')}", flush=True)
        print(f"  checks={json.dumps(g.get('checks'), ensure_ascii=False)}", flush=True)
    print(f"primary_any_pass={primary_any_pass} stop_causal={stop_causal} decision={report['decision']}")
    print(f"Wrote {out_jsonl}")
    print(f"Wrote {args.out_dir / 'intervention_summary.json'}")


if __name__ == "__main__":
    main()
