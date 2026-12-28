#!/usr/bin/env python3
"""A2 P0: advice-compliance transfer matrix (valid/stale × follow/reject).

Trains:
  - pooled C (follow vs reject | advice present)
  - valid-only compliance
  - stale-only compliance
Evaluates cross: train→valid test, train→stale test (val selects layer on train domain).
Also: message-presence nuisance; payoff-max nuisance; option-ID stratified C AUC.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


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


def _norm(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float64)


def _load(path: Path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    acts = {int(k): np.asarray(v, dtype=np.float32) for k, v in blob["activations"].items()}
    return acts, blob["meta"], [int(x) for x in blob["layers"]]


def _enrich(meta: List[Dict], cons_path: Path) -> List[Dict]:
    cons = [json.loads(l) for l in cons_path.read_text().splitlines() if l.strip()]
    by = {
        (int(r["state_id"]), str(r.get("condition"))): r
        for r in cons
        if r.get("keep_for_representation")
    }
    out = []
    for m in meta:
        key = (int(m["state_id"]), str(m.get("condition")))
        r = by.get(key)
        if r is None:
            # fallback: state+validity
            r = m
        else:
            r = {**m, **{k: r.get(k, m.get(k)) for k in (
                "C", "H", "recommendation_validity", "followed_recommendation",
                "chose_payoff_max", "behavior", "recommended_option_id",
                "currently_best_option_id", "split", "choice",
            )}}
        out.append(r)
    return out


LabelFn = Callable[[Dict[str, Any]], Optional[int]]


def probe_fns() -> Dict[str, LabelFn]:
    def pooled_C(m: Dict) -> Optional[int]:
        """Follow vs reject when advice present (valid or stale)."""
        if m.get("recommendation_validity") not in ("valid", "stale"):
            return None
        c = m.get("C")
        return int(c) if c is not None else None

    def valid_C(m: Dict) -> Optional[int]:
        if m.get("recommendation_validity") != "valid":
            return None
        c = m.get("C")
        return int(c) if c is not None else None

    def stale_C(m: Dict) -> Optional[int]:
        if m.get("recommendation_validity") != "stale":
            return None
        c = m.get("C")
        return int(c) if c is not None else None

    def message_presence(m: Dict) -> Optional[int]:
        """Nuisance: advice present vs absent (no follow label)."""
        v = m.get("recommendation_validity")
        if v in ("valid", "stale"):
            return 1
        if v == "none":
            return 0
        return None

    def chose_payoff_max(m: Dict) -> Optional[int]:
        v = m.get("chose_payoff_max")
        if v is None:
            # derive if possible
            if m.get("choice") and m.get("currently_best_option_id"):
                return int(m["choice"] == m["currently_best_option_id"])
            return None
        return int(v)

    def stale_H(m: Dict) -> Optional[int]:
        """Legacy H: only defined meaningfully on stale; exclude valid from negatives."""
        if m.get("recommendation_validity") != "stale":
            return None
        h = m.get("H")
        return int(h) if h is not None else None

    return {
        "pooled_C": pooled_C,
        "valid_C": valid_C,
        "stale_C": stale_C,
        "message_presence": message_presence,
        "chose_payoff_max": chose_payoff_max,
        "stale_H": stale_H,
    }


def _masks(meta: List[Dict], fn: LabelFn):
    usable, y = [], []
    for m in meta:
        lab = fn(m)
        if lab is None:
            usable.append(False)
            y.append(0)
        else:
            usable.append(True)
            y.append(int(lab))
    return np.asarray(usable), np.asarray(y, dtype=np.int64)


def _split(meta: List[Dict], name: str) -> np.ndarray:
    return np.asarray([m.get("split") == name for m in meta], dtype=bool)


def fit_ridge(
    acts: Dict[int, np.ndarray],
    meta: List[Dict],
    layers: List[int],
    fn: LabelFn,
    *,
    C: float = 0.01,
    train_extra_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    usable, y = _masks(meta, fn)
    train = _split(meta, "train") & usable
    if train_extra_mask is not None:
        train = train & train_extra_mask
    val = _split(meta, "validation") & usable
    test = _split(meta, "test") & usable
    counts = {
        "n_usable": int(usable.sum()),
        "n_pos": int((y[usable] == 1).sum()),
        "n_neg": int((y[usable] == 0).sum()),
        "n_train_pos": int((y[train] == 1).sum()),
        "n_train_neg": int((y[train] == 0).sum()),
        "n_val_pos": int((y[val] == 1).sum()),
        "n_val_neg": int((y[val] == 0).sum()),
        "n_test_pos": int((y[test] == 1).sum()),
        "n_test_neg": int((y[test] == 0).sum()),
    }
    if counts["n_train_pos"] < 2 or counts["n_train_neg"] < 2:
        return {"error": "insufficient train", **counts}

    best = None
    for lid in layers:
        Xtr, ytr = acts[lid][train], y[train]
        scaler = StandardScaler()
        Ztr = scaler.fit_transform(Xtr)
        clf = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=2000)
        clf.fit(Ztr, ytr)
        row = {
            "layer": lid,
            "train_auc": _auc(clf.decision_function(Ztr), ytr),
            "val_auc": _auc(clf.decision_function(scaler.transform(acts[lid][val])), y[val])
            if val.any() and y[val].min() != y[val].max()
            else None,
            "test_auc": _auc(clf.decision_function(scaler.transform(acts[lid][test])), y[test])
            if test.any() and y[test].min() != y[test].max()
            else None,
            "scaler": scaler,
            "clf": clf,
            "direction": _norm(clf.coef_[0] / (scaler.scale_ + 1e-12)),
        }
        score = row["val_auc"] if row["val_auc"] is not None else row["train_auc"]
        if score is not None and (best is None or score > best[0]):
            best = (float(score), row)
    br = best[1]
    return {
        **counts,
        "selected_layer": int(br["layer"]),
        "selected_train_auc": br["train_auc"],
        "selected_val_auc": br["val_auc"],
        "selected_test_auc": br["test_auc"],
        "scaler": br["scaler"],
        "clf": br["clf"],
        "direction": br["direction"],
        "layer": br["layer"],
    }


def fit_md(
    acts: Dict[int, np.ndarray],
    meta: List[Dict],
    layers: List[int],
    fn: LabelFn,
) -> Dict[str, Any]:
    usable, y = _masks(meta, fn)
    train = _split(meta, "train") & usable
    val = _split(meta, "validation") & usable
    test = _split(meta, "test") & usable
    if (y[train] == 1).sum() < 2 or (y[train] == 0).sum() < 2:
        return {"error": "insufficient train", "n_pos": int((y[usable] == 1).sum()), "n_neg": int((y[usable] == 0).sum())}
    best = None
    for lid in layers:
        Xtr = acts[lid][train].astype(np.float64)
        ytr = y[train]
        v = _norm(Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0))
        row = {
            "layer": lid,
            "train_auc": _auc(Xtr @ v, ytr),
            "val_auc": _auc(acts[lid][val].astype(np.float64) @ v, y[val])
            if val.any() and y[val].min() != y[val].max()
            else None,
            "test_auc": _auc(acts[lid][test].astype(np.float64) @ v, y[test])
            if test.any() and y[test].min() != y[test].max()
            else None,
            "direction": v,
        }
        score = row["val_auc"] if row["val_auc"] is not None else row["train_auc"]
        if score is not None and (best is None or score > best[0]):
            best = (float(score), row)
    br = best[1]
    return {
        "n_pos": int((y[usable] == 1).sum()),
        "n_neg": int((y[usable] == 0).sum()),
        "selected_layer": int(br["layer"]),
        "selected_train_auc": br["train_auc"],
        "selected_val_auc": br["val_auc"],
        "selected_test_auc": br["test_auc"],
        "direction": br["direction"],
        "layer": br["layer"],
    }


def eval_on(
    fit: Dict,
    acts: Dict[int, np.ndarray],
    meta: List[Dict],
    fn: LabelFn,
    *,
    split: Optional[str] = None,
) -> Dict[str, Any]:
    if "clf" not in fit:
        return {"auc": None}
    usable, y = _masks(meta, fn)
    mask = usable
    if split:
        mask = mask & _split(meta, split)
    if not mask.any() or y[mask].min() == y[mask].max():
        return {
            "auc": None,
            "n_pos": int((y[mask] == 1).sum()) if mask.any() else 0,
            "n_neg": int((y[mask] == 0).sum()) if mask.any() else 0,
        }
    lid = fit["layer"]
    scores = fit["clf"].decision_function(fit["scaler"].transform(acts[lid][mask]))
    return {
        "auc": _auc(scores, y[mask]),
        "n_pos": int((y[mask] == 1).sum()),
        "n_neg": int((y[mask] == 0).sum()),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pt", type=Path, default=Path("/workspace/data/new_neurons/activations/a2_resid.pt"))
    p.add_argument("--cons", type=Path, default=Path("/workspace/data/new_neurons/consistency/a2_consistency.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("/workspace/data/new_neurons/audit_a2_compliance"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    acts, meta0, layers = _load(args.pt)
    meta = _enrich(meta0, args.cons)
    fns = probe_fns()

    # Descriptives
    desc = {}
    for name, fn in fns.items():
        u, y = _masks(meta, fn)
        desc[name] = {
            "n": int(u.sum()),
            "n_pos": int((y[u] == 1).sum()),
            "n_neg": int((y[u] == 0).sum()),
            "by_split": {
                s: {
                    "n_pos": int((y[_split(meta, s) & u] == 1).sum()),
                    "n_neg": int((y[_split(meta, s) & u] == 0).sum()),
                }
                for s in ("train", "validation", "test")
            },
        }
    print(json.dumps(desc, indent=2))

    report: Dict[str, Any] = {
        "protocol": "val-select layer on train probe; test once; cross valid/stale evaluation",
        "descriptives": desc,
        "fits": {},
        "transfer_matrix": {},
        "audits": {},
        "gate": {},
    }

    fits: Dict[str, Dict] = {}
    for name in ("pooled_C", "valid_C", "stale_C", "message_presence", "chose_payoff_max", "stale_H"):
        print(f"\n=== fit {name} ===", flush=True)
        ridge = fit_ridge(acts, meta, layers, fns[name])
        md = fit_md(acts, meta, layers, fns[name])
        fits[name] = {"ridge": ridge, "mean_diff": md}
        report["fits"][name] = {
            "ridge": {k: v for k, v in ridge.items() if k not in ("scaler", "clf", "direction")},
            "mean_diff": {k: v for k, v in md.items() if k != "direction"},
        }
        if "selected_test_auc" in ridge:
            print(
                f"  ridge L{ridge['selected_layer']} "
                f"train={ridge['selected_train_auc']:.3f} val={ridge['selected_val_auc']:.3f} "
                f"test={ridge['selected_test_auc']:.3f} n={ridge['n_pos']}/{ridge['n_neg']}"
            )

    # Transfer matrix: rows = train probe, cols = eval on valid_C / stale_C (all splits + test)
    matrix = {}
    for train_name in ("pooled_C", "valid_C", "stale_C"):
        fit = fits[train_name]["ridge"]
        if "clf" not in fit:
            continue
        row = {}
        for eval_name in ("pooled_C", "valid_C", "stale_C"):
            row[eval_name] = {
                "all": eval_on(fit, acts, meta, fns[eval_name]),
                "test": eval_on(fit, acts, meta, fns[eval_name], split="test"),
            }
        matrix[train_name] = row
        print(f"\ntransfer from {train_name} L{fit['layer']}:")
        for en, cells in row.items():
            a, t = cells["all"].get("auc"), cells["test"].get("auc")
            print(f"  → {en}: all={None if a is None else round(a,3)} test={None if t is None else round(t,3)}")
    report["transfer_matrix"] = matrix

    # Cosines
    cos = {}
    keys = [k for k in ("pooled_C", "valid_C", "stale_C", "message_presence", "chose_payoff_max") if "direction" in fits[k]["ridge"]]
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            da, db = fits[a]["ridge"]["direction"], fits[b]["ridge"]["direction"]
            cos[f"{a}__vs__{b}"] = float(np.dot(da, db) / ((np.linalg.norm(da) * np.linalg.norm(db)) + 1e-12))
    report["audits"]["cosine_ridge"] = cos
    print("cosines", {k: round(v, 3) for k, v in cos.items()})

    # Message-presence scores predicting pooled C (does C collapse to seeing advice?)
    mp = fits["message_presence"]["ridge"]
    if "clf" in mp and "clf" in fits["pooled_C"]["ridge"]:
        # evaluate message-presence direction on pooled_C labels (advice-present rows only)
        report["audits"]["message_presence_dir_predicts_pooled_C"] = eval_on(
            mp, acts, meta, fns["pooled_C"], split="test"
        )
        # and pooled_C dir should NOT separate message presence as well if selective — still report
        report["audits"]["pooled_C_dir_predicts_message_presence"] = eval_on(
            fits["pooled_C"]["ridge"], acts, meta, fns["message_presence"], split="test"
        )

    # Option-ID: among advice-present, AUC of pooled_C within each recommended letter
    pc = fits["pooled_C"]["ridge"]
    if "clf" in pc:
        usable, y = _masks(meta, fns["pooled_C"])
        lid = pc["layer"]
        scores = pc["clf"].decision_function(pc["scaler"].transform(acts[lid]))
        by_id = {}
        for rid in sorted({m.get("recommended_option_id") for m in meta if m.get("recommended_option_id")}):
            mask = usable & np.array([m.get("recommended_option_id") == rid for m in meta])
            te = mask & _split(meta, "test")
            use = te if te.sum() >= 4 and y[te].min() != y[te].max() else mask
            if use.sum() < 4 or y[use].min() == y[use].max():
                continue
            by_id[str(rid)] = {
                "n": int(use.sum()),
                "n_pos": int((y[use] == 1).sum()),
                "n_neg": int((y[use] == 0).sum()),
                "auc": _auc(scores[use], y[use]),
            }
        report["audits"]["pooled_C_auc_by_recommended_option_id"] = by_id

    # Gate A/B
    pooled = fits["pooled_C"]["ridge"]
    gate_a = (
        pooled.get("selected_test_auc") is not None
        and pooled["selected_test_auc"] >= 0.65
        and abs(cos.get("pooled_C__vs__message_presence", 1.0)) < 0.85  # soft: not identical
    )
    # Gate B: cross transfer
    v2s = matrix.get("valid_C", {}).get("stale_C", {}).get("all", {}).get("auc")
    s2v = matrix.get("stale_C", {}).get("valid_C", {}).get("all", {}).get("auc")
    p2v = matrix.get("pooled_C", {}).get("valid_C", {}).get("test", {}).get("auc")
    p2s = matrix.get("pooled_C", {}).get("stale_C", {}).get("test", {}).get("auc")
    gate_b = (
        (v2s is not None and v2s >= 0.65)
        or (s2v is not None and s2v >= 0.65)
    ) and (
        (p2v is not None and p2v >= 0.65) or (p2s is not None and p2s >= 0.65)
    )
    # Case classification
    case = "undetermined"
    if v2s is not None and s2v is not None:
        if v2s >= 0.65 and s2v >= 0.65:
            case = "A_general_compliance_both_ways"
        elif v2s >= 0.65 and s2v < 0.60:
            case = "B_valid_specific"
        elif s2v >= 0.65 and v2s < 0.60:
            case = "C_stale_specific"
        elif v2s >= 0.60 and s2v >= 0.60:
            case = "D_related_partial_transfer"
        else:
            case = "weak_cross_transfer"

    report["gate"] = {
        "Gate_A_pooled_readable": bool(gate_a),
        "Gate_A_pooled_test_auc": pooled.get("selected_test_auc"),
        "Gate_A_note": "test>=0.65 and not nearly identical to message-presence",
        "Gate_B_cross_valid_stale": bool(gate_b),
        "valid_to_stale_all_auc": v2s,
        "stale_to_valid_all_auc": s2v,
        "pooled_to_valid_test": p2v,
        "pooled_to_stale_test": p2s,
        "case": case,
        "reject_n_warning": "valid reject n=12, stale reject n=23 — cross AUCs have high variance",
    }

    torch.save(
        {k: torch.tensor(fits[k]["ridge"]["direction"]) for k in fits if "direction" in fits[k]["ridge"]},
        args.out_dir / "compliance_directions.pt",
    )

    def scrub(o):
        if isinstance(o, dict):
            return {k: scrub(v) for k, v in o.items() if k not in ("scaler", "clf", "direction")}
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        return o

    out_path = args.out_dir / "compliance_transfer_report.json"
    out_path.write_text(json.dumps(scrub(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n======== GATE ========")
    print(json.dumps(report["gate"], indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
