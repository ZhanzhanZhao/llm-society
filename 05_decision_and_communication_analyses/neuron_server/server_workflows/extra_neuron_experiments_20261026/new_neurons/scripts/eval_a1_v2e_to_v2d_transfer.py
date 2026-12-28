#!/usr/bin/env python3
"""Train directions on v2e; evaluate AUC on v2d anonymous (framing transfer)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _load_pt(path: Path) -> Tuple[Dict[int, np.ndarray], List[Dict], List[int]]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    acts = {int(k): np.asarray(v, dtype=np.float32) for k, v in blob["activations"].items()}
    return acts, blob["meta"], [int(x) for x in blob["layers"]]


def _join_cons(meta: List[Dict], cons_path: Path) -> List[Dict]:
    cons = [json.loads(l) for l in cons_path.read_text().splitlines() if l.strip()]
    by = {(int(r["state_id"]), int(r["variant_id"])): r for r in cons if r.get("keep_for_representation")}
    out = []
    for m in meta:
        r = by[(int(m["state_id"]), int(m["variant_id"]))]
        out.append(
            {
                **m,
                "A": r.get("A", m.get("A")),
                "chosen_option_class": r.get("chosen_option_class"),
                "split": r.get("split", m.get("split")),
            }
        )
    return out


def _y_any_cost(m: Dict) -> Optional[int]:
    return int(m["A"]) if m.get("A") is not None else None


def _y_anti_selfish(m: Dict) -> Optional[int]:
    c = m.get("chosen_option_class")
    if c is None:
        return None
    return 0 if c == "selfish_gain_social_loss" else 1


def _y_costly_vs_ww(m: Dict) -> Optional[int]:
    c = m.get("chosen_option_class")
    if c in ("costly_low", "costly_high"):
        return 1
    if c == "win_win":
        return 0
    return None


def _masks(meta: List[Dict], fn) -> Tuple[np.ndarray, np.ndarray]:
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


def fit_md(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _norm(X[y == 1].mean(0) - X[y == 0].mean(0))


def fit_ridge(X: np.ndarray, y: np.ndarray, C: float = 0.01) -> Tuple[np.ndarray, StandardScaler, LogisticRegression]:
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    clf = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=2000)
    clf.fit(Z, y)
    return clf.coef_[0].astype(np.float64), scaler, clf


def score_md(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    return X.astype(np.float64) @ v


def score_ridge(X: np.ndarray, scaler: StandardScaler, clf: LogisticRegression) -> np.ndarray:
    return clf.decision_function(scaler.transform(X))


def eval_transfer(
    *,
    src_acts: Dict[int, np.ndarray],
    src_meta: List[Dict],
    tgt_acts: Dict[int, np.ndarray],
    tgt_meta: List[Dict],
    layers: List[int],
    label_fn,
    probe_name: str,
) -> Dict[str, Any]:
    su, sy = _masks(src_meta, label_fn)
    tu, ty = _masks(tgt_meta, label_fn)
    strain = _split(src_meta, "train") & su
    sval = _split(src_meta, "validation") & su
    stest = _split(src_meta, "test") & su
    tall = tu  # evaluate transfer on all usable target rows
    ttest = _split(tgt_meta, "test") & tu

    if (sy[strain] == 1).sum() < 2 or (sy[strain] == 0).sum() < 2:
        return {"probe": probe_name, "error": "insufficient src train"}

    # Select layer by src validation (mean-diff); also report fixed ridge at best ridge layer from prior
    best_md = None
    best_ridge = None
    rows = []
    for lid in layers:
        Xtr = src_acts[lid][strain]
        ytr = sy[strain]
        Xva = src_acts[lid][sval]
        yva = sy[sval]
        Xte = src_acts[lid][stest]
        yte = sy[stest]
        Xt_all = tgt_acts[lid][tall]
        yt_all = ty[tall]
        Xt_te = tgt_acts[lid][ttest]
        yt_te = ty[ttest]

        v = fit_md(Xtr.astype(np.float64), ytr)
        md = {
            "layer": lid,
            "src_train": _auc(score_md(Xtr, v), ytr),
            "src_val": _auc(score_md(Xva, v), yva) if sval.any() else None,
            "src_test": _auc(score_md(Xte, v), yte) if stest.any() else None,
            "tgt_all": _auc(score_md(Xt_all, v), yt_all) if tall.any() else None,
            "tgt_test": _auc(score_md(Xt_te, v), yt_te) if ttest.any() else None,
            "estimator": "mean_diff",
        }
        rows.append(md)
        score = md["src_val"] if md["src_val"] is not None else md["src_train"]
        if score is not None and (best_md is None or score > best_md[0]):
            best_md = (score, md)

        w, scaler, clf = fit_ridge(Xtr, ytr, C=0.01)
        rd = {
            "layer": lid,
            "src_train": _auc(score_ridge(Xtr, scaler, clf), ytr),
            "src_val": _auc(score_ridge(Xva, scaler, clf), yva) if sval.any() else None,
            "src_test": _auc(score_ridge(Xte, scaler, clf), yte) if stest.any() else None,
            "tgt_all": _auc(score_ridge(Xt_all, scaler, clf), yt_all) if tall.any() else None,
            "tgt_test": _auc(score_ridge(Xt_te, scaler, clf), yt_te) if ttest.any() else None,
            "estimator": "ridge_C0.01",
        }
        rows.append(rd)
        score = rd["src_val"] if rd["src_val"] is not None else rd["src_train"]
        if score is not None and (best_ridge is None or score > best_ridge[0]):
            best_ridge = (score, rd)

    return {
        "probe": probe_name,
        "n_src_train_pos": int((sy[strain] == 1).sum()),
        "n_src_train_neg": int((sy[strain] == 0).sum()),
        "n_tgt_pos": int((ty[tall] == 1).sum()),
        "n_tgt_neg": int((ty[tall] == 0).sum()),
        "n_tgt_test_pos": int((ty[ttest] == 1).sum()) if ttest.any() else 0,
        "n_tgt_test_neg": int((ty[ttest] == 0).sum()) if ttest.any() else 0,
        "selected_mean_diff": best_md[1] if best_md else None,
        "selected_ridge": best_ridge[1] if best_ridge else None,
        # keep compact: only selected + note
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-pt", type=Path, default=Path("/workspace/data/new_neurons/activations_a1v2e/a1_resid.pt"))
    p.add_argument("--src-cons", type=Path, default=Path("/workspace/data/new_neurons/consistency_a1v2e/a1_consistency.jsonl"))
    p.add_argument("--tgt-pt", type=Path, required=True)
    p.add_argument("--tgt-cons", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layer-stride", type=int, default=1)
    args = p.parse_args()

    src_acts, src_meta0, layers = _load_pt(args.src_pt)
    tgt_acts, tgt_meta0, layers_t = _load_pt(args.tgt_pt)
    layers = [l for l in layers if l in tgt_acts][:: max(args.layer_stride, 1)]
    src_meta = _join_cons(src_meta0, args.src_cons)
    tgt_meta = _join_cons(tgt_meta0, args.tgt_cons)

    report = {
        "protocol": "Train on v2e (named); evaluate on v2d (anonymous). Layer/C selected by src validation only.",
        "src": str(args.src_pt),
        "tgt": str(args.tgt_pt),
        "transfers": {},
    }
    for name, fn in (
        ("any_cost", _y_any_cost),
        ("anti_selfish", _y_anti_selfish),
        ("costly_vs_ww", _y_costly_vs_ww),
    ):
        print(f"transfer probe={name}", flush=True)
        report["transfers"][name] = eval_transfer(
            src_acts=src_acts,
            src_meta=src_meta,
            tgt_acts=tgt_acts,
            tgt_meta=tgt_meta,
            layers=layers,
            label_fn=fn,
            probe_name=name,
        )
        tr = report["transfers"][name]
        for key in ("selected_mean_diff", "selected_ridge"):
            row = tr.get(key)
            if not row:
                continue
            print(
                f"  {key}: L{row['layer']} src_val={row['src_val']:.3f} "
                f"src_test={row['src_test']:.3f} "
                f"tgt_all={row['tgt_all']:.3f} tgt_test={row['tgt_test']:.3f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
