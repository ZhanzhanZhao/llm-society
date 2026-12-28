from __future__ import annotations

import argparse
from typing import Dict, Any, Tuple

import numpy as np
import torch
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    explained_variance_score,
)
from sklearn.model_selection import train_test_split


def to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_token_dataset(pt_path: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    专门针对 token_dataset_* .pt：
      期望结构为 {"X": Tensor[N,D], "y": Tensor[N], "meta": {...}}.
    返回:
      X: [N, D] float32
      y: [N] float32
      meta: dict
    """
    obj: Dict[str, Any] = torch.load(pt_path, map_location="cpu")
    if not isinstance(obj, dict):
        raise RuntimeError(f"{pt_path} is not a dict. Got type={type(obj)}")

    if "X" not in obj or "y" not in obj:
        raise RuntimeError(
            f"{pt_path} must contain keys 'X' and 'y'. Found keys={list(obj.keys())}"
        )

    X = to_numpy(obj["X"]).astype(np.float32)
    y = to_numpy(obj["y"]).astype(np.float32).reshape(-1)
    if X.ndim != 2:
        raise RuntimeError(f"X must be 2D [N,D], got shape {X.shape}")
    if y.ndim != 1:
        raise RuntimeError(f"y must be 1D [N], got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise RuntimeError(f"X rows != y len: {X.shape[0]} vs {y.shape[0]}")

    meta = obj.get("meta", {})
    print(
        f"[Load] X={X.shape}, y={y.shape}, "
        f"scene={meta.get('scene','')}, answer_mode={meta.get('answer_mode','')}, "
        f"feature_mode={meta.get('feature_mode','')}"
    )
    return X, y, meta


def train_linear_regression(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    seed: int,
    alpha: float,
    max_iter: int,
    tol: float,
    model_type: str,
) -> Dict[str, Any]:
    """
    在 token 级别特征上训练一个单独的 Ridge 回归模型，并在 held-out test 上评估。
    返回:
      dict 包含 coef / intercept / alpha 以及各种指标。
    """
    N, D = X.shape
    print(f"[Stats] N={N}, D={D}, model_type={model_type}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
    )
    print(
        f"[Split] train={X_tr.shape[0]} test={X_te.shape[0]}, "
        f"test_size={test_size}, seed={seed}"
    )

    if model_type == "ridge":
        model = Ridge(
            alpha=alpha,
            random_state=seed,
            max_iter=max_iter,
            tol=tol,
        )
    elif model_type == "lasso":
        model = Lasso(
            alpha=alpha,
            random_state=seed,
            max_iter=max_iter,
            tol=tol,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    print(
        f"[Train] {model_type}("
        f"alpha={alpha}, max_iter={max_iter}, tol={tol})"
    )
    model.fit(X_tr, y_tr)

    y_hat = model.predict(X_te)

    mse = float(mean_squared_error(y_te, y_hat))
    mae = float(mean_absolute_error(y_te, y_hat))
    r2 = float(r2_score(y_te, y_hat))
    evs = float(explained_variance_score(y_te, y_hat))

    # Pearson 相关系数（兼容 token_lr_train.py 的风格）
    if np.var(y_te) > 0 and np.var(y_hat) > 0:
        pearson = float(np.corrcoef(y_te, y_hat)[0, 1])
    else:
        pearson = float("nan")

    print("\n[Eval]")
    print(f"  mse={mse:.6f}")
    print(f"  mae={mae:.6f}")
    print(f"  r2={r2:.6f}")
    print(f"  explained_var={evs:.6f}")
    print(f"  pearson={pearson:.6f}" if pearson == pearson else "  pearson=nan")

    coef = model.coef_.reshape(-1).astype(np.float32)
    intercept = np.asarray(model.intercept_, dtype=np.float32).reshape(-1)

    nnz = int((coef != 0).sum())
    print("\n[Weights]")
    if model_type == "ridge":
        print(
            f"  nnz={nnz} "
            "(sparsity not enforced for Ridge, for reference only)"
        )
    else:
        print(f"  nnz={nnz} (non-zero coefficients under L1 penalty)")

    return {
        "coef": torch.tensor(coef, dtype=torch.float32),
        "intercept": torch.tensor(intercept, dtype=torch.float32),
        "alpha": float(alpha),
        "model_type": model_type,
        "metrics": {
            "mse": mse,
            "mae": mae,
            "r2": r2,
            "explained_var": evs,
            "pearson": pearson,
        },
    }


def parse_args():
    ap = argparse.ArgumentParser(
        description=(
            "Train a single linear regression model (ridge or lasso) "
            "on token_dataset_*.pt."
        ),
    )
    ap.add_argument(
        "--dataset_pt",
        type=str,
        required=True,
        help='Path to token_dataset_*.pt (must contain {"X","y","meta"}).',
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for train/test split and solvers.",
    )
    ap.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Test split ratio.",
    )
    ap.add_argument(
        "--model_type",
        type=str,
        default="ridge",
        choices=["ridge", "lasso"],
        help="Type of linear model to train: 'ridge' or 'lasso'.",
    )
    ap.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Regularization strength (alpha) for Ridge/Lasso.",
    )
    ap.add_argument(
        "--max_iter",
        type=int,
        default=1000,
        help="Maximum number of iterations for solvers.",
    )
    ap.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="Optimization tolerance for solvers.",
    )
    ap.add_argument(
        "--out_model",
        type=str,
        default="pt/token_linear.pt",
        help=(
            "Save linear-model coef/intercept/alpha/model_type to this pt file."
        ),
    )
    return ap.parse_args()


def main():
    args = parse_args()
    X, y, meta = load_token_dataset(args.dataset_pt)

    res = train_linear_regression(
        X=X,
        y=y,
        test_size=args.test_size,
        seed=args.seed,
        alpha=args.alpha,
        max_iter=args.max_iter,
        tol=args.tol,
        model_type=args.model_type,
    )

    out_obj = {
        "coef": res["coef"],
        "intercept": res["intercept"],
        "alpha": res["alpha"],
        "model_type": res["model_type"],
        "meta": meta,
        "dataset_pt": args.dataset_pt,
    }
    out_path = args.out_model
    torch.save(out_obj, out_path)
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    main()

