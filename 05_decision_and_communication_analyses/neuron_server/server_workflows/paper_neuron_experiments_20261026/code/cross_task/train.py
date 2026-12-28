from __future__ import annotations

import argparse
from typing import Tuple, Dict, Any, Optional

import numpy as np
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


# --------------------------
# Helpers
# --------------------------
def to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_dataset_any(pt_path: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    试图从 dataset.pt 中解析出 (X, y).
    支持以下常见结构之一：

    A) {"X": [N,D], "y": [N]}  (最推荐)
    B) {"features": [N,D], "labels": [N]}
    C) {"x": [N,D], "y": [N]}
    D) {"answer": [N_pos,D], "other": [N_other,D]}
       -> 组装 X = [answer; other], y = [1...; 0...]
    E) {"pos": [N_pos,D], "neg": [N_neg,D]}
       -> 组装 X = [pos; neg], y = [1...; 0...]

    若你内部是 list[Tensor]，也可被堆叠。
    """
    obj: Dict[str, Any] = torch.load(pt_path, map_location="cpu", weights_only=True)

    if not isinstance(obj, dict):
        raise RuntimeError(f"{pt_path} is not a dict. Got type={type(obj)}")

    print("[Load] keys:", sorted(obj.keys()))

    # Case A/B/C: X,y 直接存在
    key_pairs = [
        ("X", "y"),
        ("features", "labels"),
        ("x", "y"),
        ("X", "labels"),
        ("features", "y"),
    ]
    for kx, ky in key_pairs:
        if kx in obj and ky in obj:
            X = obj[kx]
            y = obj[ky]
            X = to_numpy(X)
            y = to_numpy(y).astype(np.int64)

            if X.ndim != 2:
                # list of vectors -> stack
                if isinstance(obj[kx], (list, tuple)):
                    X = np.stack([to_numpy(v) for v in obj[kx]], axis=0)
                else:
                    raise RuntimeError(f"{kx} must be 2D [N,D], got shape {X.shape}")
            if y.ndim != 1:
                if isinstance(obj[ky], (list, tuple)):
                    y = np.asarray([int(v) for v in obj[ky]], dtype=np.int64)
                else:
                    raise RuntimeError(f"{ky} must be 1D [N], got shape {y.shape}")

            if X.shape[0] != y.shape[0]:
                raise RuntimeError(f"X rows != y len: {X.shape[0]} vs {y.shape[0]}")

            print(f"[Load] detected ({kx},{ky}) -> X={X.shape}, y={y.shape}, pos={int(y.sum())}, neg={int((y==0).sum())}")
            return X, y, dict(obj.get("meta") or {})

    # Case D: answer/other
    if "answer" in obj and "other" in obj:
        A = to_numpy(obj["answer"])
        O = to_numpy(obj["other"])
        if A.ndim != 2:
            A = np.stack([to_numpy(v) for v in obj["answer"]], axis=0)
        if O.ndim != 2:
            O = np.stack([to_numpy(v) for v in obj["other"]], axis=0)

        X = np.concatenate([A, O], axis=0)
        y = np.concatenate([np.ones(A.shape[0], dtype=np.int64), np.zeros(O.shape[0], dtype=np.int64)], axis=0)
        print(f"[Load] detected (answer,other) -> answer={A.shape}, other={O.shape} -> X={X.shape}, y={y.shape}")
        return X, y, dict(obj.get("meta") or {})

    # Case E: pos/neg
    for kp, kn in [("pos", "neg"), ("positive", "negative")]:
        if kp in obj and kn in obj:
            P = to_numpy(obj[kp])
            N = to_numpy(obj[kn])
            if P.ndim != 2:
                P = np.stack([to_numpy(v) for v in obj[kp]], axis=0)
            if N.ndim != 2:
                N = np.stack([to_numpy(v) for v in obj[kn]], axis=0)

            X = np.concatenate([P, N], axis=0)
            y = np.concatenate([np.ones(P.shape[0], dtype=np.int64), np.zeros(N.shape[0], dtype=np.int64)], axis=0)
            print(f"[Load] detected ({kp},{kn}) -> pos={P.shape}, neg={N.shape} -> X={X.shape}, y={y.shape}")
            return X, y, dict(obj.get("meta") or {})

    raise RuntimeError(
        "Cannot infer dataset structure from dataset.pt.\n"
        "Supported: {X,y} / {features,labels} / {answer,other} / {pos,neg}.\n"
        f"Found keys: {sorted(obj.keys())}"
    )


def report_weights(theta: np.ndarray):
    """
    theta shape: [D]
    输出：
    - 正权重占比（全维度口径）
    - 非零权重占比（稀疏度）
    - 在非零权重里，正权重占比
    """
    D = theta.size
    nz = (theta != 0)
    nnz = int(nz.sum())
    pos = int((theta > 0).sum())
    neg = int((theta < 0).sum())

    pos_ratio_all = pos / D
    nnz_ratio = nnz / D
    pos_ratio_nz = (pos / nnz) if nnz > 0 else 0.0

    print("\n[Weights]")
    print(f"  D={D}")
    print(f"  nnz={nnz} ({nnz_ratio:.4f})")
    print(f"  pos={pos} ({pos_ratio_all:.4f} of all dims)")
    print(f"  neg={neg} ({neg / D:.4f} of all dims)")
    print(f"  pos among nonzero = {pos_ratio_nz:.4f}")


# --------------------------
# Main
# --------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_pt", type=str, required=True, help="Single dataset.pt containing 1000 pos + 3000 neg")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--C", type=float, default=1.0, help="Inverse reg strength. Smaller => stronger regularization.")
    ap.add_argument("--max_iter", type=int, default=5000)
    ap.add_argument("--out_model", type=str, default="lr_l1.pt", help="Save sklearn coef/intercept to this pt")
    ap.add_argument(
        "--model_id",
        type=str,
        default=None,
        help="Base model identifier to store in the checkpoint; overrides dataset meta.",
    )
    args = ap.parse_args()

    X, y, dataset_meta = load_dataset_any(args.dataset_pt)

    # 基本检查：你说 1000 pos + 3000 neg
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    print(f"[Stats] N={len(y)} pos={pos} neg={neg}")

    # Train/val split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y
    )

    # L1 Logistic Regression
    # saga 支持 L1 且大规模更稳
    clf = LogisticRegression(
        penalty="l1",
        solver="saga",
        C=args.C,
        max_iter=args.max_iter,
        random_state=args.seed,
        n_jobs=-1,
        verbose=0,
    )
    clf.fit(X_tr, y_tr)

    # Evaluate
    prob = clf.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(np.int64)

    acc = accuracy_score(y_te, pred)
    try:
        auc = roc_auc_score(y_te, prob)
    except Exception:
        auc = float("nan")

    p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_te, pred)

    print("\n[Eval]")
    print(f"  acc={acc:.4f} auc={auc:.4f} precision={p:.4f} recall={r:.4f} f1={f1:.4f}")
    print("  confusion_matrix [[tn fp],[fn tp]]:")
    print(cm)

    # Weights report
    theta = clf.coef_.reshape(-1)  # [D]
    report_weights(theta)

    # Save
    torch.save(
        {
            "coef": torch.tensor(theta, dtype=torch.float32),
            "intercept": torch.tensor(clf.intercept_.reshape(-1), dtype=torch.float32),
            "C": float(args.C),
            # Persist the feature schema with the support indices.  The indices
            # are only meaningful for data extracted from the same base model.
            "feature_dim": int(theta.size),
            "feature_mode": dataset_meta.get("feature_mode"),
            "model_id": args.model_id or dataset_meta.get(
                "model_id",
                dataset_meta.get("model_name", dataset_meta.get("model_path")),
            ),
            "dataset_meta": dataset_meta,
        },
        args.out_model
    )
    print(f"\n[Saved] {args.out_model}")


if __name__ == "__main__":
    main()
