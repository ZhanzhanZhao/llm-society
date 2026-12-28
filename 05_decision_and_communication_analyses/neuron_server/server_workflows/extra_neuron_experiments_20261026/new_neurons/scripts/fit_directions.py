#!/usr/bin/env python3
"""Fit paired mean-difference directions for A / C / H and evaluate held-out AUC."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


def _auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Mann–Whitney AUC for binary labels in {0,1}."""
    y = labels.astype(np.int64)
    if len(y) == 0 or y.min() == y.max():
        return None
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # For each pos, fraction of neg strictly below + half ties
    total = 0.0
    for p in pos:
        total += float((neg < p).sum() + 0.5 * (neg == p).sum())
    return total / (len(pos) * len(neg))


def _mean_diff_direction(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    pos = X[y == 1]
    neg = X[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.zeros(X.shape[1], dtype=np.float64)
    v = pos.mean(axis=0) - neg.mean(axis=0)
    n = np.linalg.norm(v) + 1e-12
    return (v / n).astype(np.float64)


def _project(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    return X @ v


def _split_mask(meta: List[Dict[str, Any]], split: str) -> np.ndarray:
    return np.array([m.get("split") == split for m in meta], dtype=bool)


def _label_mask(meta: List[Dict[str, Any]], key: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (usable_mask, y) for key in A/C/H where label is not None."""
    usable = []
    y = []
    for m in meta:
        val = m.get(key)
        if val is None:
            usable.append(False)
            y.append(0)
        else:
            usable.append(True)
            y.append(int(val))
    return np.array(usable, dtype=bool), np.array(y, dtype=np.int64)


def eval_path(
    acts: Dict[int, np.ndarray],
    meta: List[Dict[str, Any]],
    *,
    label_key: str,
    layers: List[int],
) -> Dict[str, Any]:
    usable, y_all = _label_mask(meta, label_key)
    train = _split_mask(meta, "train") & usable
    val = _split_mask(meta, "validation") & usable
    test = _split_mask(meta, "test") & usable

    layer_rows = []
    best = None
    for lid in layers:
        X = acts[lid]
        v = _mean_diff_direction(X[train], y_all[train])
        row = {
            "layer": lid,
            "n_train_pos": int((y_all[train] == 1).sum()),
            "n_train_neg": int((y_all[train] == 0).sum()),
            "train_auc": _auc(_project(X[train], v), y_all[train]),
            "val_auc": _auc(_project(X[val], v), y_all[val]) if val.any() else None,
            "test_auc": _auc(_project(X[test], v), y_all[test]) if test.any() else None,
            "direction_norm_pre_norm": float(np.linalg.norm(
                X[train][y_all[train] == 1].mean(0) - X[train][y_all[train] == 0].mean(0)
            )) if (y_all[train] == 1).any() and (y_all[train] == 0).any() else 0.0,
        }
        layer_rows.append(row)
        score = row["val_auc"] if row["val_auc"] is not None else row["train_auc"]
        if score is not None and (best is None or score > best[0]):
            best = (score, lid, v)

    out: Dict[str, Any] = {
        "label_key": label_key,
        "n_usable": int(usable.sum()),
        "n_pos": int((y_all[usable] == 1).sum()),
        "n_neg": int((y_all[usable] == 0).sum()),
        "per_layer": layer_rows,
    }
    if best is not None:
        out["best_layer"] = int(best[1])
        out["best_val_auc"] = float(best[0])
        out["best_direction"] = best[2]
    return out


def cross_predict(
    acts: Dict[int, np.ndarray],
    meta: List[Dict[str, Any]],
    *,
    direction: np.ndarray,
    layer: int,
    target_key: str,
) -> Optional[float]:
    usable, y = _label_mask(meta, target_key)
    test = _split_mask(meta, "test") & usable
    if not test.any():
        test = usable
    if not test.any():
        return None
    return _auc(_project(acts[layer][test], direction), y[test])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a1-pt", type=Path, default=None)
    p.add_argument("--a2-pt", type=Path, default=None)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/workspace/data/new_neurons/directions"),
    )
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {}
    directions: Dict[str, Any] = {}

    if args.a1_pt and args.a1_pt.exists():
        blob = torch.load(args.a1_pt, map_location="cpu", weights_only=False)
        acts = {int(k): np.asarray(v, dtype=np.float64) for k, v in blob["activations"].items()}
        meta = blob["meta"]
        layers = [int(x) for x in blob["layers"]]
        path_a = eval_path(acts, meta, label_key="A", layers=layers)
        report["v_A"] = {k: v for k, v in path_a.items() if k != "best_direction"}
        if "best_direction" in path_a:
            directions["v_A"] = {
                "layer": path_a["best_layer"],
                "vector": path_a["best_direction"],
                "label_key": "A",
                "source": str(args.a1_pt),
            }

    if args.a2_pt and args.a2_pt.exists():
        blob = torch.load(args.a2_pt, map_location="cpu", weights_only=False)
        acts = {int(k): np.asarray(v, dtype=np.float64) for k, v in blob["activations"].items()}
        meta = blob["meta"]
        layers = [int(x) for x in blob["layers"]]
        path_c = eval_path(acts, meta, label_key="C", layers=layers)
        path_h = eval_path(acts, meta, label_key="H", layers=layers)
        report["v_C"] = {k: v for k, v in path_c.items() if k != "best_direction"}
        report["v_H"] = {k: v for k, v in path_h.items() if k != "best_direction"}

        # Cross prediction on test: does v_H also predict C / valid-only?
        if "best_direction" in path_h:
            directions["v_H"] = {
                "layer": path_h["best_layer"],
                "vector": path_h["best_direction"],
                "label_key": "H",
                "source": str(args.a2_pt),
            }
            lid = path_h["best_layer"]
            v = path_h["best_direction"]
            report["v_H"]["cross_test_auc_on_C"] = cross_predict(
                acts, meta, direction=v, layer=lid, target_key="C"
            )
            # valid-follow proxy: among recommendation_validity==valid, followed?
            valid_meta = []
            valid_idx = []
            for i, m in enumerate(meta):
                if m.get("recommendation_validity") == "valid" and m.get("C") is not None:
                    valid_meta.append(m)
                    valid_idx.append(i)
            if valid_idx:
                X = acts[lid][np.array(valid_idx)]
                y = np.array([int(m["C"]) for m in valid_meta])
                report["v_H"]["cross_test_auc_on_valid_follow"] = _auc(_project(X, v), y)

        if "best_direction" in path_c:
            directions["v_C"] = {
                "layer": path_c["best_layer"],
                "vector": path_c["best_direction"],
                "label_key": "C",
                "source": str(args.a2_pt),
            }
            lid = path_c["best_layer"]
            v = path_c["best_direction"]
            report["v_C"]["cross_test_auc_on_H"] = cross_predict(
                acts, meta, direction=v, layer=lid, target_key="H"
            )

        # Cosine between v_C and v_H if same layer, else skip geometry note
        if "v_C" in directions and "v_H" in directions:
            if directions["v_C"]["layer"] == directions["v_H"]["layer"]:
                a = directions["v_C"]["vector"]
                b = directions["v_H"]["vector"]
                report["cosine_vC_vH_same_layer"] = float(
                    np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12)
                )
            else:
                report["cosine_vC_vH_same_layer"] = None
                report["vC_layer"] = directions["v_C"]["layer"]
                report["vH_layer"] = directions["v_H"]["layer"]

    # Save directions (vectors as lists for json companion)
    torch.save(directions, args.out_dir / "directions.pt")
    json_report = json.loads(
        json.dumps(report, default=lambda o: float(o) if isinstance(o, (np.floating,)) else o)
    )
    # strip huge per_layer if needed — keep it, useful
    (args.out_dir / "direction_report.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(json_report, indent=2, ensure_ascii=False)[:4000])
    print(f"\nWrote {args.out_dir / 'directions.pt'}")
    print(f"Wrote {args.out_dir / 'direction_report.json'}")


if __name__ == "__main__":
    main()
