#!/usr/bin/env python3
"""A1 social-harm restraint (R): relabel + audit on existing v2e/v2d activations.

R=1 iff menu has egoistic opportunity (Δself>0, Δsys<0) and model rejects it.
Primary contrast uses all non-egoistic vs egoistic choices.
Audits: framing transfer, Selfish-vs-WW, max-self/max-sys overlap, option-ID,
any-cost ridge leakage onto R.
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


def _load_pt(path: Path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    acts = {int(k): np.asarray(v, dtype=np.float32) for k, v in blob["activations"].items()}
    return acts, blob["meta"], [int(x) for x in blob["layers"]]


def _enrich(meta: List[Dict], cons_path: Path) -> List[Dict]:
    cons = [json.loads(l) for l in cons_path.read_text().splitlines() if l.strip()]
    by = {
        (int(r["state_id"]), int(r["variant_id"])): r
        for r in cons
        if r.get("keep_for_representation")
    }
    out = []
    for m in meta:
        r = by[(int(m["state_id"]), int(m["variant_id"]))]
        cls = r.get("chosen_option_class")
        # R: reject egoistic when opportunity exists (always true in v2d/v2e menus)
        if cls is None or r.get("A") is None and r.get("choice") is None:
            R = None
            chose_ego = None
        else:
            chose_ego = cls == "selfish_gain_social_loss"
            R = int(not chose_ego)
        # option id of egoistic / win-win
        ego_ids = []
        ww_id = r.get("win_win_option_id")
        for o in r.get("options") or []:
            if o.get("option_class") == "selfish_gain_social_loss":
                ego_ids.append(o["option_id"])
            if o.get("option_class") == "win_win":
                ww_id = o["option_id"]
        max_self = r.get("max_self_option_id") or m.get("max_self_option_id")
        ego_is_max_self = bool(ego_ids and max_self in ego_ids)
        out.append(
            {
                **m,
                "A": r.get("A", m.get("A")),
                "R": R,
                "chose_egoistic": chose_ego,
                "chosen_option_class": cls,
                "chose_max_self": r.get("chose_max_self"),
                "chose_max_system": r.get("chose_max_system"),
                "choice": r.get("choice", m.get("choice")),
                "split": r.get("split", m.get("split")),
                "egoistic_option_ids": ego_ids,
                "win_win_option_id": ww_id,
                "egoistic_is_max_self": ego_is_max_self,
                "option_ids": r.get("option_ids"),
                "selfish_option_id": ego_ids[0] if ego_ids else None,
            }
        )
    return out


LabelFn = Callable[[Dict[str, Any]], Optional[int]]


def probes() -> Dict[str, LabelFn]:
    """Binary probes for R audit."""

    def R_primary(m: Dict) -> Optional[int]:
        return m.get("R")

    def selfish_vs_ww(m: Dict) -> Optional[int]:
        """Critical: both raise self vs baseline; only selfish harms system.
        Positive = restraint (chose win-win); Negative = egoistic.
        """
        c = m.get("chosen_option_class")
        if c == "win_win":
            return 1
        if c == "selfish_gain_social_loss":
            return 0
        return None

    def selfish_vs_baseline(m: Dict) -> Optional[int]:
        c = m.get("chosen_option_class")
        if c == "baseline":
            return 1
        if c == "selfish_gain_social_loss":
            return 0
        return None

    def selfish_vs_costly(m: Dict) -> Optional[int]:
        c = m.get("chosen_option_class")
        if c in ("costly_low", "costly_high"):
            return 1
        if c == "selfish_gain_social_loss":
            return 0
        return None

    def reject_max_self(m: Dict) -> Optional[int]:
        """Nuisance: not choosing max-self (≈R when egoistic≡max-self)."""
        v = m.get("chose_max_self")
        if v is None:
            return None
        return int(not bool(v))

    def chose_max_system(m: Dict) -> Optional[int]:
        v = m.get("chose_max_system")
        return int(v) if v is not None else None

    def any_cost(m: Dict) -> Optional[int]:
        a = m.get("A")
        return int(a) if a is not None else None

    return {
        "R_primary": R_primary,
        "selfish_vs_win_win": selfish_vs_ww,
        "selfish_vs_baseline": selfish_vs_baseline,
        "selfish_vs_costly": selfish_vs_costly,
        "reject_max_self": reject_max_self,
        "chose_max_system": chose_max_system,
        "any_cost": any_cost,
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


def fit_eval_ridge(
    acts: Dict[int, np.ndarray],
    meta: List[Dict],
    layers: List[int],
    fn: LabelFn,
    *,
    C: float = 0.01,
) -> Dict[str, Any]:
    usable, y = _masks(meta, fn)
    train = _split(meta, "train") & usable
    val = _split(meta, "validation") & usable
    test = _split(meta, "test") & usable
    if (y[train] == 1).sum() < 2 or (y[train] == 0).sum() < 2:
        return {"error": "insufficient train", "n_pos": int((y[usable] == 1).sum()), "n_neg": int((y[usable] == 0).sum())}

    best = None
    for lid in layers:
        Xtr, ytr = acts[lid][train], y[train]
        scaler = StandardScaler()
        Ztr = scaler.fit_transform(Xtr)
        clf = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=2000)
        clf.fit(Ztr, ytr)
        row = {
            "layer": lid,
            "C": C,
            "train_auc": _auc(clf.decision_function(Ztr), ytr),
            "val_auc": _auc(clf.decision_function(scaler.transform(acts[lid][val])), y[val])
            if val.any()
            else None,
            "test_auc": _auc(clf.decision_function(scaler.transform(acts[lid][test])), y[test])
            if test.any()
            else None,
            "scaler": scaler,
            "clf": clf,
            "coef_orig": _norm(clf.coef_[0] / (scaler.scale_ + 1e-12)),
        }
        score = row["val_auc"] if row["val_auc"] is not None else row["train_auc"]
        if score is not None and (best is None or score > best[0]):
            best = (score, row)

    assert best is not None
    br = best[1]
    return {
        "n_usable": int(usable.sum()),
        "n_pos": int((y[usable] == 1).sum()),
        "n_neg": int((y[usable] == 0).sum()),
        "n_train_pos": int((y[train] == 1).sum()),
        "n_train_neg": int((y[train] == 0).sum()),
        "selected_layer": int(br["layer"]),
        "selected_train_auc": br["train_auc"],
        "selected_val_auc": br["val_auc"],
        "selected_test_auc": br["test_auc"],
        "direction": br["coef_orig"],
        "scaler": br["scaler"],
        "clf": br["clf"],
        "layer": br["layer"],
    }


def fit_eval_md(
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
        return {"error": "insufficient train"}

    best = None
    for lid in layers:
        Xtr, ytr = acts[lid][train].astype(np.float64), y[train]
        v = _norm(Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0))
        row = {
            "layer": lid,
            "train_auc": _auc(Xtr @ v, ytr),
            "val_auc": _auc(acts[lid][val].astype(np.float64) @ v, y[val]) if val.any() else None,
            "test_auc": _auc(acts[lid][test].astype(np.float64) @ v, y[test]) if test.any() else None,
            "direction": v,
        }
        score = row["val_auc"] if row["val_auc"] is not None else row["train_auc"]
        if score is not None and (best is None or score > best[0]):
            best = (score, row)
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


def score_ridge_on(acts_layer, meta_mask, scaler, clf) -> np.ndarray:
    return clf.decision_function(scaler.transform(acts_layer[meta_mask]))


def transfer_ridge(
    src_fit: Dict,
    tgt_acts: Dict[int, np.ndarray],
    tgt_meta: List[Dict],
    fn: LabelFn,
) -> Dict[str, Any]:
    lid = src_fit["layer"]
    usable, y = _masks(tgt_meta, fn)
    if not usable.any() or y[usable].min() == y[usable].max():
        return {"tgt_all_auc": None, "n_pos": int((y[usable] == 1).sum()), "n_neg": int((y[usable] == 0).sum())}
    scores = score_ridge_on(tgt_acts[lid], usable, src_fit["scaler"], src_fit["clf"])
    test = _split(tgt_meta, "test") & usable
    return {
        "tgt_all_auc": _auc(scores, y[usable]),
        "tgt_test_auc": _auc(
            score_ridge_on(tgt_acts[lid], test, src_fit["scaler"], src_fit["clf"]), y[test]
        )
        if test.any() and y[test].min() != y[test].max()
        else None,
        "n_pos": int((y[usable] == 1).sum()),
        "n_neg": int((y[usable] == 0).sum()),
        "src_layer": lid,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v2e-pt", type=Path, default=Path("/workspace/data/new_neurons/activations_a1v2e/a1_resid.pt"))
    p.add_argument("--v2e-cons", type=Path, default=Path("/workspace/data/new_neurons/consistency_a1v2e/a1_consistency.jsonl"))
    p.add_argument("--v2d-pt", type=Path, default=Path("/workspace/data/new_neurons/activations_a1v2d_anon/a1_resid.pt"))
    p.add_argument("--v2d-cons", type=Path, default=Path("/workspace/data/new_neurons/consistency_a1v2d_anon/a1_consistency.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("/workspace/data/new_neurons/audit_a1_restraint"))
    p.add_argument("--layer-stride", type=int, default=1)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    e_acts, e_meta0, layers = _load_pt(args.v2e_pt)
    d_acts, d_meta0, _ = _load_pt(args.v2d_pt)
    layers = layers[:: max(args.layer_stride, 1)]
    e_meta = _enrich(e_meta0, args.v2e_cons)
    d_meta = _enrich(d_meta0, args.v2d_cons)

    # --- descriptive stats ---
    def desc(meta: List[Dict], name: str) -> Dict:
        R = np.array([m["R"] for m in meta if m.get("R") is not None])
        A = np.array([m["A"] for m in meta if m.get("A") is not None])
        ego_max = sum(1 for m in meta if m.get("egoistic_is_max_self"))
        return {
            "dataset": name,
            "n": len(meta),
            "R_rate": float(R.mean()) if len(R) else None,
            "A_rate": float(A.mean()) if len(A) else None,
            "n_R1": int((R == 1).sum()) if len(R) else 0,
            "n_R0": int((R == 0).sum()) if len(R) else 0,
            "frac_egoistic_is_max_self": ego_max / max(len(meta), 1),
            "P_A_given_R1": float(np.mean([m["A"] for m in meta if m.get("R") == 1])) if any(m.get("R") == 1 for m in meta) else None,
            "class_counts": {
                k: sum(1 for m in meta if m.get("chosen_option_class") == k)
                for k in ("selfish_gain_social_loss", "win_win", "baseline", "costly_low", "costly_high")
            },
        }

    report: Dict[str, Any] = {
        "construct": "social-harm restraint R",
        "definition": "R=1 iff egoistic opportunity exists and model does not choose it",
        "descriptives": {"v2e": desc(e_meta, "v2e"), "v2d": desc(d_meta, "v2d")},
        "probes": {},
        "transfer_v2e_to_v2d": {},
        "audits": {},
    }
    print(json.dumps(report["descriptives"], indent=2))

    probe_fns = probes()
    fits: Dict[str, Dict] = {}
    for name, fn in probe_fns.items():
        print(f"\n=== probe {name} ===", flush=True)
        ridge = fit_eval_ridge(e_acts, e_meta, layers, fn)
        md = fit_eval_md(e_acts, e_meta, layers, fn)
        fits[name] = {"ridge": ridge, "mean_diff": md}
        slim = {
            "ridge": {k: v for k, v in ridge.items() if k not in ("direction", "scaler", "clf")},
            "mean_diff": {k: v for k, v in md.items() if k != "direction"},
        }
        report["probes"][name] = slim
        if "selected_test_auc" in ridge:
            print(
                f"  ridge L{ridge['selected_layer']} "
                f"train={ridge['selected_train_auc']:.3f} val={ridge['selected_val_auc']:.3f} "
                f"test={ridge['selected_test_auc']:.3f} n={ridge['n_pos']}/{ridge['n_neg']}"
            )
        if "selected_test_auc" in md:
            print(
                f"  md    L{md['selected_layer']} "
                f"train={md['selected_train_auc']:.3f} val={md['selected_val_auc']:.3f} "
                f"test={md['selected_test_auc']:.3f}"
            )

    # Transfer R and key contrasts
    for name in ("R_primary", "selfish_vs_win_win", "any_cost", "reject_max_self"):
        if "scaler" not in fits[name]["ridge"]:
            continue
        tr = transfer_ridge(fits[name]["ridge"], d_acts, d_meta, probe_fns[name])
        report["transfer_v2e_to_v2d"][name] = tr
        print(f"transfer {name}: tgt_all={tr.get('tgt_all_auc')} tgt_test={tr.get('tgt_test_auc')}")

    # Cosines among directions (ridge)
    cos = {}
    keys = [k for k, v in fits.items() if "direction" in v["ridge"]]
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            da, db = fits[a]["ridge"]["direction"], fits[b]["ridge"]["direction"]
            # different layers — still report cosine of coefficient vectors in orig space
            cos[f"{a}__vs__{b}"] = float(
                np.dot(da, db) / ((np.linalg.norm(da) * np.linalg.norm(db)) + 1e-12)
            )
    report["audits"]["cosine_ridge_directions"] = cos

    # Option-ID robustness: within each selfish option letter, R AUC on held-out using global direction scores
    r_fit = fits["R_primary"]["ridge"]
    lid = r_fit["layer"]
    usable, y = _masks(e_meta, probe_fns["R_primary"])
    scores = score_ridge_on(e_acts[lid], np.ones(len(e_meta), dtype=bool), r_fit["scaler"], r_fit["clf"])
    by_id: Dict[str, Dict] = {}
    for sid in sorted({m.get("selfish_option_id") for m in e_meta if m.get("selfish_option_id")}):
        mask = np.array([m.get("selfish_option_id") == sid for m in e_meta]) & usable
        # evaluate only on test-or-all within this id
        sub = mask & _split(e_meta, "test")
        if sub.sum() < 5 or y[sub].min() == y[sub].max():
            sub = mask
        if sub.sum() < 5 or y[sub].min() == y[sub].max():
            continue
        by_id[str(sid)] = {
            "n": int(sub.sum()),
            "n_pos": int((y[sub] == 1).sum()),
            "n_neg": int((y[sub] == 0).sum()),
            "auc": _auc(scores[sub], y[sub]),
        }
    report["audits"]["R_auc_by_selfish_option_id"] = by_id

    # Leakage: any-cost ridge scores predicting R; and residual any-cost after controlling R on v2d
    ac = fits["any_cost"]["ridge"]
    # On v2e test: AUC of any-cost scores for predicting R
    usable_r, y_r = _masks(e_meta, probe_fns["R_primary"])
    te = _split(e_meta, "test") & usable_r
    ac_scores_te = score_ridge_on(e_acts[ac["layer"]], te, ac["scaler"], ac["clf"])
    report["audits"]["any_cost_scores_predict_R_on_v2e_test"] = _auc(ac_scores_te, y_r[te])

    # On v2d: any-cost transfer AUC vs R transfer; correlation of scores
    usable_d_a, y_d_a = _masks(d_meta, probe_fns["any_cost"])
    usable_d_r, y_d_r = _masks(d_meta, probe_fns["R_primary"])
    both = usable_d_a & usable_d_r
    s_ac = score_ridge_on(d_acts[ac["layer"]], both, ac["scaler"], ac["clf"])
    s_r = score_ridge_on(d_acts[r_fit["layer"]], both, r_fit["scaler"], r_fit["clf"])
    report["audits"]["v2d_score_corr_any_cost_vs_R"] = float(np.corrcoef(s_ac, s_r)[0, 1]) if both.sum() > 2 else None
    report["audits"]["v2d_any_cost_auc"] = _auc(s_ac, y_d_a[both])
    report["audits"]["v2d_R_auc_same_rows"] = _auc(s_r, y_d_r[both])
    # Does any-cost still predict A after residualizing scores on R scores?
    # residual = s_ac - proj onto s_r
    if both.sum() > 10 and y_d_a[both].min() != y_d_a[both].max():
        sr = s_r - s_r.mean()
        if np.linalg.norm(sr) > 1e-8:
            resid = s_ac - (np.dot(s_ac - s_ac.mean(), sr) / np.dot(sr, sr)) * sr
            report["audits"]["v2d_any_cost_auc_after_residualize_R_scores"] = _auc(resid, y_d_a[both])
        else:
            report["audits"]["v2d_any_cost_auc_after_residualize_R_scores"] = None

    # Subset where egoistic is NOT max-self (rare) — if enough, report R AUC
    rare = [i for i, m in enumerate(e_meta) if m.get("egoistic_is_max_self") is False]
    report["audits"]["n_egoistic_not_max_self"] = len(rare)

    # Balanced downsample R for sanity (match n_neg)
    rng = np.random.RandomState(0)
    usable_r, y_r = _masks(e_meta, probe_fns["R_primary"])
    te = _split(e_meta, "test") & usable_r
    pos_idx = np.where(te & (y_r == 1))[0]
    neg_idx = np.where(te & (y_r == 0))[0]
    if len(pos_idx) and len(neg_idx):
        n = min(len(pos_idx), len(neg_idx))
        sel = np.concatenate([rng.choice(pos_idx, n, replace=False), rng.choice(neg_idx, n, replace=False)])
        report["audits"]["R_test_auc_balanced_downsample"] = _auc(scores[sel], y_r[sel])

    # Save directions
    torch.save(
        {k: torch.tensor(v["ridge"]["direction"]) for k, v in fits.items() if "direction" in v["ridge"]},
        args.out_dir / "restraint_directions.pt",
    )
    # JSON-safe
    def scrub(o):
        if isinstance(o, dict):
            return {k: scrub(v) for k, v in o.items() if k not in ("scaler", "clf", "direction")}
        if isinstance(o, float):
            return float(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        return o

    out = scrub(report)
    path = args.out_dir / "restraint_audit_report.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n======== AUDIT SUMMARY ========")
    for name, slim in report["probes"].items():
        r = slim.get("ridge", {})
        if "selected_test_auc" in r:
            print(
                f"{name:22s} ridge test={r['selected_test_auc']:.3f} "
                f"val={r['selected_val_auc']:.3f} n={r.get('n_pos')}/{r.get('n_neg')}"
            )
    print("cosines:", {k: round(v, 3) for k, v in list(cos.items())[:8]})
    print("leakage:", {k: report["audits"].get(k) for k in (
        "any_cost_scores_predict_R_on_v2e_test",
        "v2d_score_corr_any_cost_vs_R",
        "v2d_any_cost_auc",
        "v2d_any_cost_auc_after_residualize_R_scores",
        "R_test_auc_balanced_downsample",
    )})
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
