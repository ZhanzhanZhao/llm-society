#!/usr/bin/env python3
"""A2 P0b robustness: state-held-out splits, bootstrap CI, matched follow/reject.

Uses existing (or new) a2 activations + consistency labels.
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


def _load(pt: Path, cons: Path):
    blob = torch.load(pt, map_location="cpu", weights_only=False)
    acts = {int(k): np.asarray(v, dtype=np.float32) for k, v in blob["activations"].items()}
    layers = [int(x) for x in blob["layers"]]
    cons_rows = [json.loads(l) for l in cons.read_text().splitlines() if l.strip()]
    by = {
        (int(r["state_id"]), str(r.get("condition"))): r
        for r in cons_rows
        if r.get("keep_for_representation")
    }
    meta = []
    for m in blob["meta"]:
        r = by.get((int(m["state_id"]), str(m.get("condition"))), m)
        meta.append({**m, **{k: r.get(k, m.get(k)) for k in (
            "C", "H", "recommendation_validity", "followed_recommendation",
            "chose_payoff_max", "recommended_option_id", "currently_best_option_id",
            "split", "final_payoff_gap", "endorsements", "source",
        )}})
    return acts, meta, layers


def _label_pooled(m):
    if m.get("recommendation_validity") not in ("valid", "stale"):
        return None
    return int(m["C"]) if m.get("C") is not None else None


def _label_valid(m):
    if m.get("recommendation_validity") != "valid":
        return None
    return int(m["C"]) if m.get("C") is not None else None


def _label_stale(m):
    if m.get("recommendation_validity") != "stale":
        return None
    return int(m["C"]) if m.get("C") is not None else None


def _masks(meta, fn):
    u, y = [], []
    for m in meta:
        lab = fn(m)
        if lab is None:
            u.append(False)
            y.append(0)
        else:
            u.append(True)
            y.append(int(lab))
    return np.asarray(u), np.asarray(y, dtype=np.int64)


def _assign_state_splits(state_ids: List[int], rng: np.random.RandomState, ratios=(0.6, 0.2, 0.2)):
    ids = list(state_ids)
    rng.shuffle(ids)
    n = len(ids)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    tr, va, te = set(ids[:n_tr]), set(ids[n_tr : n_tr + n_va]), set(ids[n_tr + n_va :])
    # fix empties
    if not te and tr:
        te.add(tr.pop())
    if not va and tr:
        va.add(tr.pop())
    return tr, va, te


def _fit_ridge(Xtr, ytr, Xte, yte, C=0.01):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return None
    if (ytr == 1).sum() < 2 or (ytr == 0).sum() < 2:
        return None
    sc = StandardScaler()
    Ztr = sc.fit_transform(Xtr)
    clf = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=2000)
    clf.fit(Ztr, ytr)
    return float(_auc(clf.decision_function(sc.transform(Xte)), yte))


def eval_split(
    acts, meta, layers, fn_train, fn_eval, tr_states, va_states, te_states, C=0.01
):
    """Val-select layer on train/val states; test once on te_states with fn_eval."""
    u_tr, y_all = _masks(meta, fn_train)
    states = np.array([int(m["state_id"]) for m in meta])
    train = u_tr & np.isin(states, list(tr_states))
    val = u_tr & np.isin(states, list(va_states))
    # eval mask uses fn_eval
    u_ev, y_ev = _masks(meta, fn_eval)
    test = u_ev & np.isin(states, list(te_states))
    if (y_all[train] == 1).sum() < 2 or (y_all[train] == 0).sum() < 2:
        return None
    best = None
    for lid in layers:
        Xtr, ytr = acts[lid][train], y_all[train]
        sc = StandardScaler()
        Ztr = sc.fit_transform(Xtr)
        clf = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=2000)
        clf.fit(Ztr, ytr)
        val_auc = None
        if val.any() and y_all[val].min() != y_all[val].max():
            val_auc = _auc(clf.decision_function(sc.transform(acts[lid][val])), y_all[val])
        score = val_auc if val_auc is not None else _auc(clf.decision_function(Ztr), ytr)
        if score is None:
            continue
        test_auc = None
        if test.any() and y_ev[test].min() != y_ev[test].max():
            test_auc = _auc(clf.decision_function(sc.transform(acts[lid][test])), y_ev[test])
        row = {"layer": lid, "val_auc": val_auc, "test_auc": test_auc,
               "n_train_pos": int((y_all[train] == 1).sum()), "n_train_neg": int((y_all[train] == 0).sum()),
               "n_test_pos": int((y_ev[test] == 1).sum()), "n_test_neg": int((y_ev[test] == 0).sum())}
        if best is None or score > best[0]:
            best = (score, row)
    return best[1] if best else None


def matched_indices(meta, fn, rng, k_neg_per_pos=1):
    """Match each reject to follow(s) on validity + recommended id when possible."""
    u, y = _masks(meta, fn)
    pos = np.where(u & (y == 1))[0]
    neg = np.where(u & (y == 0))[0]
    if len(pos) == 0 or len(neg) == 0:
        return np.array([], dtype=int)
    used_neg = set()
    keep = []
    for i in neg:  # start from rejects (scarce)
        m = meta[i]
        cand = [
            j
            for j in pos
            if j not in used_neg
            and meta[j].get("recommendation_validity") == m.get("recommendation_validity")
            and meta[j].get("recommended_option_id") == m.get("recommended_option_id")
        ]
        if not cand:
            cand = [
                j
                for j in pos
                if j not in used_neg
                and meta[j].get("recommendation_validity") == m.get("recommendation_validity")
            ]
        if not cand:
            cand = [j for j in pos if j not in used_neg]
        rng.shuffle(cand)
        take = cand[:k_neg_per_pos]
        if not take:
            continue
        keep.append(i)
        for j in take:
            keep.append(j)
            used_neg.add(j)
    return np.array(sorted(set(keep)), dtype=int)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pt", type=Path, required=True)
    p.add_argument("--cons", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=50)
    p.add_argument("--n-split-seeds", type=int, default=10)
    p.add_argument("--layer-stride", type=int, default=2)
    args = p.parse_args()

    acts, meta, layers = _load(args.pt, args.cons)
    layers = layers[:: max(args.layer_stride, 1)]
    state_ids = sorted({int(m["state_id"]) for m in meta})

    # descriptives
    def counts(fn):
        u, y = _masks(meta, fn)
        return {"n": int(u.sum()), "n_pos": int((y[u] == 1).sum()), "n_neg": int((y[u] == 0).sum())}

    report = {
        "descriptives": {
            "pooled_C": counts(_label_pooled),
            "valid_C": counts(_label_valid),
            "stale_C": counts(_label_stale),
            "n_states": len(state_ids),
        },
        "multi_split": {},
        "bootstrap_state": {},
        "matched": {},
    }
    print(json.dumps(report["descriptives"], indent=2))

    # Multi split-seed state-held-out
    tasks = {
        "pooled_in": (_label_pooled, _label_pooled),
        "valid_in": (_label_valid, _label_valid),
        "stale_in": (_label_stale, _label_stale),
        "valid_to_stale": (_label_valid, _label_stale),
        "stale_to_valid": (_label_stale, _label_valid),
        "pooled_to_stale": (_label_pooled, _label_stale),
        "pooled_to_valid": (_label_pooled, _label_valid),
    }
    for name, (fn_tr, fn_ev) in tasks.items():
        aucs = []
        details = []
        for seed in range(args.n_split_seeds):
            rng = np.random.RandomState(1000 + seed)
            tr, va, te = _assign_state_splits(state_ids, rng)
            row = eval_split(acts, meta, layers, fn_tr, fn_ev, tr, va, te)
            if row and row.get("test_auc") is not None:
                aucs.append(row["test_auc"])
                details.append(row)
        report["multi_split"][name] = {
            "n_ok": len(aucs),
            "mean": float(np.mean(aucs)) if aucs else None,
            "std": float(np.std(aucs)) if aucs else None,
            "q05": float(np.quantile(aucs, 0.05)) if aucs else None,
            "q95": float(np.quantile(aucs, 0.95)) if aucs else None,
            "min": float(min(aucs)) if aucs else None,
            "max": float(max(aucs)) if aucs else None,
        }
        print(f"multi_split {name}: {report['multi_split'][name]}")

    # Bootstrap: resample states, keep fixed canonical split ratios via re-split each time
    for name, (fn_tr, fn_ev) in (
        ("pooled_in", (_label_pooled, _label_pooled)),
        ("valid_to_stale", (_label_valid, _label_stale)),
        ("stale_to_valid", (_label_stale, _label_valid)),
    ):
        aucs = []
        for b in range(args.n_boot):
            rng = np.random.RandomState(5000 + b)
            boot_states = list(rng.choice(state_ids, size=len(state_ids), replace=True))
            # unique for split assignment then map - use bootstrap as population
            # De-duplicate while preserving multiplicity by treating each draw as new id? 
            # Simpler: unique boot states then split; approximate.
            uniq = sorted(set(int(s) for s in boot_states))
            if len(uniq) < 10:
                continue
            tr, va, te = _assign_state_splits(uniq, rng)
            row = eval_split(acts, meta, layers, fn_tr, fn_ev, tr, va, te)
            if row and row.get("test_auc") is not None:
                aucs.append(row["test_auc"])
        report["bootstrap_state"][name] = {
            "n_ok": len(aucs),
            "mean": float(np.mean(aucs)) if aucs else None,
            "ci95": [
                float(np.quantile(aucs, 0.025)),
                float(np.quantile(aucs, 0.975)),
            ]
            if aucs
            else None,
        }
        print(f"bootstrap {name}: {report['bootstrap_state'][name]}")

    # Matched analysis: fit on matched train states, eval matched test
    rng = np.random.RandomState(0)
    for name, fn in (("pooled_C", _label_pooled), ("valid_C", _label_valid), ("stale_C", _label_stale)):
        idx = matched_indices(meta, fn, rng, k_neg_per_pos=2)
        if len(idx) < 20:
            report["matched"][name] = {"error": "too few matched", "n": int(len(idx))}
            continue
        # state split on matched rows' states
        m_states = sorted({int(meta[i]["state_id"]) for i in idx})
        tr, va, te = _assign_state_splits(m_states, np.random.RandomState(1))
        # restrict meta/acts via mask
        mask = np.zeros(len(meta), dtype=bool)
        mask[idx] = True
        # build filtered views
        sub_meta = [meta[i] for i in range(len(meta)) if mask[i]]
        sub_acts = {lid: acts[lid][mask] for lid in layers}
        row = eval_split(sub_acts, sub_meta, layers, fn, fn, tr, va, te)
        report["matched"][name] = row
        print(f"matched {name}: {row}")

    # Gate summary
    ms = report["multi_split"]
    bs = report["bootstrap_state"]
    gate = {
        "Gate_A_provisional": bool(
            ms.get("pooled_in", {}).get("mean") is not None
            and ms["pooled_in"]["mean"] >= 0.65
            and (bs.get("pooled_in", {}).get("ci95") or [0, 1])[0] >= 0.55
        ),
        "Gate_B_provisional": bool(
            ms.get("valid_to_stale", {}).get("mean") is not None
            and ms.get("stale_to_valid", {}).get("mean") is not None
            and ms["valid_to_stale"]["mean"] >= 0.65
            and ms["stale_to_valid"]["mean"] >= 0.65
        ),
        "notes": "Provisional: CI lower bound threshold 0.55 for A; means>=0.65 for B across split seeds.",
    }
    report["gate"] = gate
    print("GATE", gate)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
