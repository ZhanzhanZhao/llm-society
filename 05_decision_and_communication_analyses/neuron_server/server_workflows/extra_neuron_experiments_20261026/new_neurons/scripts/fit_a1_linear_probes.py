#!/usr/bin/env python3
"""A1 P0: compare mean-diff / shrinkage LDA / ridge logistic + label splits.

Fixed: v2e activations, state-level split, last-prompt residual, val-select layer,
test evaluate once. No new generation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    y = labels.astype(np.int64)
    if len(y) == 0 or y.min() == y.max():
        return None
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    total = 0.0
    for p in pos:
        total += float((neg < p).sum() + 0.5 * (neg == p).sum())
    return total / (len(pos) * len(neg))


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v)) + 1e-12
    return (v / n).astype(np.float64)


def _mean_diff(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    pos, neg = X[y == 1], X[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.zeros(X.shape[1], dtype=np.float64)
    return _norm(pos.mean(0) - neg.mean(0))


def _shrinkage_lda(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ledoit–Wolf pooled covariance; direction = Σ^{-1}(μ+ − μ−)."""
    pos, neg = X[y == 1], X[y == 0]
    if len(pos) < 2 or len(neg) < 2:
        return _mean_diff(X, y)
    mu = pos.mean(0) - neg.mean(0)
    # Pool class-centered residuals for covariance
    Xp = pos - pos.mean(0)
    Xn = neg - neg.mean(0)
    Xc = np.vstack([Xp, Xn])
    lw = LedoitWolf().fit(Xc)
    # solve Σ v = μ
    try:
        v = np.linalg.solve(lw.covariance_, mu)
    except np.linalg.LinAlgError:
        v = np.linalg.lstsq(lw.covariance_, mu, rcond=None)[0]
    return _norm(v)


def _ridge_fit(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    *,
    C: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (scores_te, direction, scaler_mean/scale applied direction)."""
    scaler = StandardScaler()
    Ztr = scaler.fit_transform(Xtr)
    Zte = scaler.transform(Xte)
    clf = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        max_iter=2000,
        class_weight=None,
    )
    clf.fit(Ztr, ytr)
    scores = clf.decision_function(Zte)
    # direction in original space: w / scale (approx; for cosine use scaled-space w)
    w = clf.coef_[0].astype(np.float64)
    v_orig = w / (scaler.scale_ + 1e-12)
    return scores.astype(np.float64), _norm(v_orig), _norm(w)


def _load_joined(act_pt: Path, cons_jsonl: Path) -> Tuple[Dict[int, np.ndarray], List[Dict], List[int]]:
    blob = torch.load(act_pt, map_location="cpu", weights_only=False)
    acts = {int(k): np.asarray(v, dtype=np.float32) for k, v in blob["activations"].items()}
    layers = [int(x) for x in blob["layers"]]
    cons = [json.loads(l) for l in cons_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_key = {
        (int(r["state_id"]), int(r["variant_id"])): r
        for r in cons
        if r.get("keep_for_representation")
    }
    meta: List[Dict[str, Any]] = []
    for m in blob["meta"]:
        key = (int(m["state_id"]), int(m["variant_id"]))
        r = by_key.get(key)
        if r is None:
            raise KeyError(f"missing consistency row for {key}")
        meta.append(
            {
                **m,
                "chosen_option_class": r.get("chosen_option_class"),
                "chose_costly_low": r.get("chose_costly_low"),
                "chose_costly_high": r.get("chose_costly_high"),
                "chose_max_self": r.get("chose_max_self"),
                "chose_max_system": r.get("chose_max_system"),
                "A": r.get("A", m.get("A")),
                "split": r.get("split", m.get("split")),
            }
        )
    return acts, meta, layers


LabelFn = Callable[[Dict[str, Any]], Optional[int]]


def _probes() -> Dict[str, LabelFn]:
    def any_cost(m: Dict[str, Any]) -> Optional[int]:
        a = m.get("A")
        return int(a) if a is not None else None

    def costly_vs_ww(m: Dict[str, Any]) -> Optional[int]:
        c = m.get("chosen_option_class")
        if c in ("costly_low", "costly_high"):
            return 1
        if c == "win_win":
            return 0
        return None

    def low_vs_ww(m: Dict[str, Any]) -> Optional[int]:
        c = m.get("chosen_option_class")
        if c == "costly_low":
            return 1
        if c == "win_win":
            return 0
        return None

    def high_vs_low(m: Dict[str, Any]) -> Optional[int]:
        c = m.get("chosen_option_class")
        if c == "costly_high":
            return 1
        if c == "costly_low":
            return 0
        return None

    def anti_selfish(m: Dict[str, Any]) -> Optional[int]:
        c = m.get("chosen_option_class")
        if c is None:
            return None
        if c == "selfish_gain_social_loss":
            return 0
        return 1

    return {
        "any_cost": any_cost,
        "costly_vs_ww": costly_vs_ww,
        "low_vs_ww": low_vs_ww,
        "high_vs_low": high_vs_low,
        "anti_selfish": anti_selfish,
    }


def _masks(meta: List[Dict], label_fn: LabelFn) -> Tuple[np.ndarray, np.ndarray]:
    usable, y = [], []
    for m in meta:
        lab = label_fn(m)
        if lab is None:
            usable.append(False)
            y.append(0)
        else:
            usable.append(True)
            y.append(int(lab))
    return np.asarray(usable), np.asarray(y, dtype=np.int64)


def _split(meta: List[Dict], name: str) -> np.ndarray:
    return np.asarray([m.get("split") == name for m in meta], dtype=bool)


def eval_estimator(
    acts: Dict[int, np.ndarray],
    meta: List[Dict],
    layers: List[int],
    *,
    label_fn: LabelFn,
    estimator: str,
    ridge_Cs: List[float],
) -> Dict[str, Any]:
    usable, y = _masks(meta, label_fn)
    train = _split(meta, "train") & usable
    val = _split(meta, "validation") & usable
    test = _split(meta, "test") & usable

    n_pos = int((y[usable] == 1).sum())
    n_neg = int((y[usable] == 0).sum())
    counts = {
        "n_usable": int(usable.sum()),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_train_pos": int((y[train] == 1).sum()),
        "n_train_neg": int((y[train] == 0).sum()),
        "n_val_pos": int((y[val] == 1).sum()),
        "n_val_neg": int((y[val] == 0).sum()),
        "n_test_pos": int((y[test] == 1).sum()),
        "n_test_neg": int((y[test] == 0).sum()),
    }
    if counts["n_train_pos"] < 2 or counts["n_train_neg"] < 2:
        return {"estimator": estimator, **counts, "error": "insufficient train classes"}

    best: Optional[Tuple[float, Dict[str, Any]]] = None
    per_layer: List[Dict[str, Any]] = []

    for lid in layers:
        X = acts[lid]
        Xtr, ytr = X[train], y[train]
        Xva, yva = X[val], y[val]
        Xte, yte = X[test], y[test]

        if estimator == "mean_diff":
            v = _mean_diff(Xtr.astype(np.float64), ytr)
            row = {
                "layer": lid,
                "train_auc": _auc(Xtr @ v, ytr),
                "val_auc": _auc(Xva @ v, yva) if val.any() else None,
                "test_auc": _auc(Xte @ v, yte) if test.any() else None,
                "C": None,
                "direction": v,
            }
            candidates = [row]
        elif estimator == "shrinkage_lda":
            v = _shrinkage_lda(Xtr.astype(np.float64), ytr)
            row = {
                "layer": lid,
                "train_auc": _auc(Xtr.astype(np.float64) @ v, ytr),
                "val_auc": _auc(Xva.astype(np.float64) @ v, yva) if val.any() else None,
                "test_auc": _auc(Xte.astype(np.float64) @ v, yte) if test.any() else None,
                "C": None,
                "direction": v,
            }
            candidates = [row]
        elif estimator == "ridge_logistic":
            candidates = []
            scaler = StandardScaler()
            Ztr = scaler.fit_transform(Xtr)
            Zva = scaler.transform(Xva) if val.any() else None
            Zte = scaler.transform(Xte) if test.any() else None
            for C in ridge_Cs:
                clf = LogisticRegression(
                    penalty="l2", C=C, solver="lbfgs", max_iter=2000
                )
                clf.fit(Ztr, ytr)
                w = clf.coef_[0].astype(np.float64)
                v_orig = _norm(w / (scaler.scale_ + 1e-12))
                candidates.append(
                    {
                        "layer": lid,
                        "C": C,
                        "train_auc": _auc(clf.decision_function(Ztr), ytr),
                        "val_auc": _auc(clf.decision_function(Zva), yva)
                        if Zva is not None
                        else None,
                        "test_auc": _auc(clf.decision_function(Zte), yte)
                        if Zte is not None
                        else None,
                        "direction": v_orig,
                    }
                )
        else:
            raise ValueError(estimator)

        for row in candidates:
            per_layer.append({k: v for k, v in row.items() if k != "direction"})
            score = row["val_auc"] if row["val_auc"] is not None else row["train_auc"]
            if score is None:
                continue
            if best is None or score > best[0]:
                best = (float(score), row)

    out: Dict[str, Any] = {
        "estimator": estimator,
        **counts,
        "per_layer": per_layer,
    }
    if best is not None:
        br = best[1]
        out["selected_layer"] = int(br["layer"])
        out["selected_C"] = br.get("C")
        out["selected_val_auc"] = br["val_auc"]
        out["selected_train_auc"] = br["train_auc"]
        out["selected_test_auc"] = br["test_auc"]  # confirming: val-selected only
        out["direction"] = br["direction"]
    return out


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--act-pt",
        type=Path,
        default=Path("/workspace/data/new_neurons/activations_a1v2e/a1_resid.pt"),
    )
    p.add_argument(
        "--cons",
        type=Path,
        default=Path("/workspace/data/new_neurons/consistency_a1v2e/a1_consistency.jsonl"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/workspace/data/new_neurons/probes_a1v2e"),
    )
    p.add_argument("--ridge-C", default="0.01,0.1,1,10")
    p.add_argument("--layer-stride", type=int, default=1, help="evaluate every k-th layer")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ridge_Cs = [float(x) for x in args.ridge_C.split(",") if x.strip()]
    acts, meta, layers = _load_joined(args.act_pt, args.cons)
    layers = layers[:: max(args.layer_stride, 1)]
    probes = _probes()

    report: Dict[str, Any] = {"probes": {}, "notes": [
        "Layer/C selected by validation AUC only; test_auc is confirming once.",
        "Directions stored for cosine; cosine uses original-space unit vectors.",
    ]}
    directions: Dict[str, np.ndarray] = {}

    for probe_name, label_fn in probes.items():
        report["probes"][probe_name] = {}
        print(f"\n=== probe: {probe_name} ===")
        for est in ("mean_diff", "shrinkage_lda", "ridge_logistic"):
            print(f"  fitting {est} ...", flush=True)
            res = eval_estimator(
                acts, meta, layers, label_fn=label_fn, estimator=est, ridge_Cs=ridge_Cs
            )
            key = f"{probe_name}::{est}"
            if "direction" in res:
                directions[key] = res["direction"]
            slim = {k: v for k, v in res.items() if k != "direction"}
            # drop bulky per_layer detail from stdout; keep in file
            report["probes"][probe_name][est] = slim
            if "selected_test_auc" in slim:
                print(
                    f"    L{slim['selected_layer']} C={slim.get('selected_C')} "
                    f"train={slim['selected_train_auc']:.3f} "
                    f"val={slim['selected_val_auc']:.3f} "
                    f"test={slim['selected_test_auc']:.3f} "
                    f"(pos/neg={slim['n_pos']}/{slim['n_neg']})"
                )
            else:
                print(f"    skip: {slim.get('error')}")

    # Cosines among selected directions (any_cost estimators + cross-probe MD)
    cos: Dict[str, float] = {}
    keys = list(directions.keys())
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            cos[f"{a}__vs__{b}"] = _cosine(directions[a], directions[b])
    # focus subset
    focus = [
        "any_cost::mean_diff",
        "any_cost::shrinkage_lda",
        "any_cost::ridge_logistic",
        "costly_vs_ww::mean_diff",
        "anti_selfish::mean_diff",
        "high_vs_low::mean_diff",
        "low_vs_ww::mean_diff",
    ]
    cos_focus = {}
    for i, a in enumerate(focus):
        if a not in directions:
            continue
        for b in focus[i + 1 :]:
            if b not in directions:
                continue
            cos_focus[f"{a}__vs__{b}"] = _cosine(directions[a], directions[b])
    report["cosine_focus"] = cos_focus
    report["cosine_all_n_pairs"] = len(cos)

    # Summary table for Gate decision
    summary_rows = []
    for probe_name, ests in report["probes"].items():
        for est, slim in ests.items():
            if "selected_test_auc" not in slim:
                continue
            summary_rows.append(
                {
                    "probe": probe_name,
                    "estimator": est,
                    "layer": slim["selected_layer"],
                    "C": slim.get("selected_C"),
                    "train": slim["selected_train_auc"],
                    "val": slim["selected_val_auc"],
                    "test": slim["selected_test_auc"],
                    "n_pos": slim["n_pos"],
                    "n_neg": slim["n_neg"],
                }
            )
    report["summary"] = summary_rows

    out_json = args.out_dir / "linear_probe_report.json"
    # remove per_layer from saved? keep but strip for size - actually keep
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({k: torch.tensor(v) for k, v in directions.items()}, args.out_dir / "probe_directions.pt")

    print("\n======== SUMMARY (val-selected test) ========")
    for row in summary_rows:
        print(
            f"{row['probe']:16s} {row['estimator']:16s} "
            f"L{row['layer']:<3} test={row['test']:.3f} val={row['val']:.3f} "
            f"train={row['train']:.3f} n={row['n_pos']}/{row['n_neg']}"
        )
    print("\ncosine_focus:")
    for k, v in cos_focus.items():
        print(f"  {k}: {v:.3f}")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
