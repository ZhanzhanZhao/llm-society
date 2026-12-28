from __future__ import annotations

import argparse
import os
from glob import glob
from typing import Dict, Any, List, Optional

import numpy as np
import torch
from sklearn.linear_model import Lasso
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    explained_variance_score,
)
from sklearn.model_selection import train_test_split


_PER_NEURON_FEATURE_MODES = frozenset({"answer_only", "move_mean"})


def feature_modes_compatible(
    ckpt_mode: Optional[str], dataset_mode: str
) -> bool:
    """True when checkpoint and token dataset share per-neuron index semantics."""
    if not ckpt_mode:
        return True
    if ckpt_mode == dataset_mode:
        return True
    return (
        ckpt_mode in _PER_NEURON_FEATURE_MODES
        and dataset_mode in _PER_NEURON_FEATURE_MODES
    )


def infer_neuron_dim(feature_dim: int, feature_mode: str) -> int:
    """Return the per-token neuron dimension represented by a feature matrix."""
    if feature_mode in _PER_NEURON_FEATURE_MODES:
        return feature_dim
    if feature_mode == "answer_plus_non_answer":
        if feature_dim % 2 != 0:
            raise RuntimeError(
                f"feature_dim ({feature_dim}) must be even when "
                "feature_mode=answer_plus_non_answer"
            )
        return feature_dim // 2
    raise ValueError(f"Unknown feature_mode: {feature_mode}")


def checkpoint_feature_dim(checkpoint: Dict[str, Any], coef: np.ndarray) -> int:
    """Read a checkpoint's schema when available, with legacy fallback to coef."""
    saved_dim = checkpoint.get("feature_dim")
    if saved_dim is None:
        return int(coef.size)  # Checkpoints written before schema metadata existed.
    saved_dim = int(saved_dim)
    if saved_dim != coef.size:
        raise RuntimeError(
            "Invalid Schelling checkpoint: feature_dim metadata "
            f"({saved_dim}) disagrees with coef length ({coef.size})."
        )
    return saved_dim


def _train_regression_single(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    alpha: float,
    seed: int,
    max_iter: int,
    tol: float,
) -> Dict[str, Any]:
    """
    使用 Lasso 回归，在固定的 train/test 划分上训练与评估。
    """
    model = Lasso(
        alpha=alpha,
        random_state=seed,
        max_iter=max_iter,
        tol=tol,
    )
    model.fit(X_tr, y_tr)

    y_hat = model.predict(X_te)

    mse = float(mean_squared_error(y_te, y_hat))
    mae = float(mean_absolute_error(y_te, y_hat))
    r2 = float(r2_score(y_te, y_hat))
    evs = float(explained_variance_score(y_te, y_hat))

    # Pearson 相关系数
    if np.var(y_te) > 0 and np.var(y_hat) > 0:
        pearson = float(np.corrcoef(y_te, y_hat)[0, 1])
    else:
        pearson = float("nan")

    return {
        "mse": mse,
        "mae": mae,
        "r2": r2,
        "explained_var": evs,
        "pearson": pearson,
        "y_hat": y_hat.astype(np.float32),
    }


def write_predictions_csv(
    out_path: str,
    y_true: np.ndarray,
    schelling_pred: np.ndarray,
    random_preds: List[np.ndarray],
) -> None:
    """
    写出宽表 CSV：第 1 列为测试集真实值，第 2 列为 Schelling 神经元预测，
    后续每列对应一组随机神经元预测（random_0, random_1, ...）。
  每行对应一个测试样本，行序与 train_test_split 后的测试集一致。
    """
    import csv

    n_test = y_true.shape[0]
    if schelling_pred.shape[0] != n_test:
        raise RuntimeError(
            f"schelling_pred length {schelling_pred.shape[0]} != y_true length {n_test}"
        )
    for i, pred in enumerate(random_preds):
        if pred.shape[0] != n_test:
            raise RuntimeError(
                f"random_preds[{i}] length {pred.shape[0]} != y_true length {n_test}"
            )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fieldnames = ["y_true", "schelling"] + [f"random_{k}" for k in range(len(random_preds))]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for i in range(n_test):
            row = [float(y_true[i]), float(schelling_pred[i])]
            row.extend(float(random_preds[k][i]) for k in range(len(random_preds)))
            writer.writerow(row)

    print(
        f"[Predictions] wrote {n_test} test rows x {len(fieldnames)} cols -> {out_path}"
    )


def run_schelling_transfer_experiments(
    X: np.ndarray,
    y: np.ndarray,
    schelling_glob: str,
    feature_mode: str,
    test_size: float,
    seed: int,
    alpha: float,
    n_random: int,
    max_iter: int,
    tol: float,
    scene: str,
    json_in: str,
    answer_mode: str,
    out_csv: str,
    out_predictions_csv: Optional[str] = None,
    ignore_feature_mode: bool = False,
) -> None:
    """
    在给定 token 场景数据集 (X,y) 上，比较：
      - Full model: 使用全部特征
      - Schelling-support: 仅保留 Schelling LR 非零系数对应的神经元（映射到特征维度）
      - Random-support: 随机选择同样数量神经元，对应特征维度
    """
    N, D_feat = X.shape
    D_neuron = infer_neuron_dim(D_feat, feature_mode)

    # 固定一次 train/test 划分，所有模型共用
    indices = np.arange(N)
    idx_tr, idx_te = train_test_split(
        indices, test_size=test_size, random_state=seed, shuffle=True
    )
    X_tr_full, X_te_full = X[idx_tr], X[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]

    # Full model baseline
    # print("[Full model] training on all features")
    # full_metrics = _train_regression_single(
    #     X_tr_full,
    #     y_tr,
    #     X_te_full,
    #     y_te,
    #     alpha=alpha,
    #     seed=seed,
    #     max_iter=max_iter,
    #     tol=tol,
    # )
    # print(f"[Full model] metrics: {full_metrics}")

    rows: List[Dict[str, Any]] = []

    # 在每个 Schelling LR 支持下做迁移
    model_paths = sorted(glob(schelling_glob))
    if not model_paths:
        raise FileNotFoundError(
            f"No Schelling LR models matched by glob: {schelling_glob}"
        )

    for mpath in model_paths:
        ckpt = torch.load(mpath, map_location="cpu", weights_only=True)
        coef = ckpt["coef"].detach().cpu().numpy().reshape(-1)
        C_schelling = float(ckpt.get("C", float("nan")))
        ckpt_dim = checkpoint_feature_dim(ckpt, coef)
        ckpt_feature_mode = ckpt.get("feature_mode")
        if ckpt_feature_mode and ckpt_feature_mode != feature_mode:
            if ignore_feature_mode or feature_modes_compatible(
                ckpt_feature_mode, feature_mode
            ):
                print(
                    f"[Warn] feature_mode mismatch (checkpoint={ckpt_feature_mode!r}, "
                    f"dataset={feature_mode!r}); continuing with per-neuron index mapping."
                )
            else:
                raise RuntimeError(
                    f"Schelling checkpoint feature_mode={ckpt_feature_mode!r}, but token "
                    f"dataset feature_mode={feature_mode!r}. Re-extract the token dataset "
                    "from the same model and feature mode used to train the checkpoint, "
                    "or pass --ignore-feature-mode to force transfer."
                )
        if ckpt_dim != D_neuron:
            model_id = ckpt.get("model_id") or "unknown (legacy checkpoint)"
            raise RuntimeError(
                "Schelling/token feature schema mismatch: "
                f"checkpoint neuron_dim={ckpt_dim} (model={model_id}) vs "
                f"token neuron_dim={D_neuron} (feature_mode={feature_mode}, "
                f"feature_dim={D_feat}). Support indices cannot be transferred across "
                "different base models. Rebuild the token dataset with the checkpoint's "
                "base model, then rerun this command."
            )

        nz = (coef != 0)
        support_idx_neuron = np.where(nz)[0]
        support_size = int(support_idx_neuron.size)
        print(
            f"[Schelling] {mpath}: D={coef.shape[0]} support_size={support_size} "
            f"nonzero_ratio={support_size / max(1, coef.shape[0]):.4f}"
        )
        if support_size == 0:
            print(f"[Warn] Schelling model {mpath} has empty support; skip.")
            continue

        # 将「神经元索引」映射到特征列
        if feature_mode in _PER_NEURON_FEATURE_MODES:
            cols_schelling = support_idx_neuron
        else:  # answer_plus_non_answer
            cols_answer = support_idx_neuron
            cols_non_answer = support_idx_neuron + D_neuron
            cols_schelling = np.concatenate([cols_answer, cols_non_answer], axis=0)

        X_tr_schelling = X_tr_full[:, cols_schelling]
        X_te_schelling = X_te_full[:, cols_schelling]

        sche_result = _train_regression_single(
            X_tr_schelling,
            y_tr,
            X_te_schelling,
            y_te,
            alpha=alpha,
            seed=seed,
            max_iter=max_iter,
            tol=tol,
        )
        sche_metrics = {k: v for k, v in sche_result.items() if k != "y_hat"}
        print(f"[Schelling-support] {mpath} metrics: {sche_metrics}")

        # 记录 full 与 schelling 行
        # rows.append(
        #     {
        #         "scene": scene,
        #         "json_in": json_in,
        #         "answer_mode": answer_mode,
        #         "feature_mode": feature_mode,
        #         "schelling_model": mpath,
        #         "C_schelling": C_schelling,
        #         "support_size": support_size,
        #         "model_type": "full",
        #         "run_id": 0,
        #         **full_metrics,
        #     }
        # )
        rows.append(
            {
                "scene": scene,
                "json_in": json_in,
                "answer_mode": answer_mode,
                "feature_mode": feature_mode,
                "schelling_model": mpath,
                "C_schelling": C_schelling,
                "support_size": support_size,
                "model_type": "schelling_support",
                "run_id": 0,
                **sche_metrics,
            }
        )

        # 随机神经元 support baseline
        rng = np.random.RandomState(seed)
        random_preds: List[np.ndarray] = []
        for k in range(n_random):
            rand_neurons = rng.choice(D_neuron, size=support_size, replace=False)
            if feature_mode in _PER_NEURON_FEATURE_MODES:
                cols_rand = rand_neurons
            else:
                cols_rand = np.concatenate(
                    [rand_neurons, rand_neurons + D_neuron], axis=0
                )

            X_tr_rand = X_tr_full[:, cols_rand]
            X_te_rand = X_te_full[:, cols_rand]
            rand_result = _train_regression_single(
                X_tr_rand,
                y_tr,
                X_te_rand,
                y_te,
                alpha=alpha,
                seed=seed + k + 1,
                max_iter=max_iter,
                tol=tol,
            )
            rand_metrics = {key: val for key, val in rand_result.items() if key != "y_hat"}
            random_preds.append(rand_result["y_hat"])

            rows.append(
                {
                    "scene": scene,
                    "json_in": json_in,
                    "answer_mode": answer_mode,
                    "feature_mode": feature_mode,
                    "schelling_model": mpath,
                    "C_schelling": C_schelling,
                    "support_size": support_size,
                    "model_type": "random_support",
                    "run_id": k,
                    **rand_metrics,
                }
            )

        if out_predictions_csv:
            pred_path = out_predictions_csv
            if len(model_paths) > 1:
                base, ext = os.path.splitext(out_predictions_csv)
                stem = os.path.splitext(os.path.basename(mpath))[0]
                pred_path = f"{base}_{stem}{ext or '.csv'}"
            write_predictions_csv(
                pred_path,
                y_true=y_te,
                schelling_pred=sche_result["y_hat"],
                random_preds=random_preds,
            )

    # 写出 CSV
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    import csv

    fieldnames = [
        "scene",
        "json_in",
        "answer_mode",
        "feature_mode",
        "schelling_model",
        "C_schelling",
        "support_size",
        "model_type",
        "run_id",
        "mse",
        "mae",
        "r2",
        "explained_var",
        "pearson",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"[Done] wrote {len(rows)} rows -> {out_csv}")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Train token-scene regression: full vs Schelling-support vs random-support."
    )
    ap.add_argument(
        "--dataset_pt",
        type=str,
        required=True,
        help='Path to dataset.pt generated by token_dataset_builder (must contain {"X","y","meta"}).',
    )
    ap.add_argument(
        "--schelling_glob",
        type=str,
        required=True,
        help="Glob pattern to match Schelling LR models (e.g., 'pt/*.pt' or 'pt_thinking/*.pt').",
    )
    ap.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Lasso regression regularization strength (alpha).",
    )
    ap.add_argument(
        "--max_iter",
        type=int,
        default=5000,
        help="Maximum number of iterations for Lasso solver.",
    )
    ap.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="Optimization tolerance for Lasso solver.",
    )
    ap.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Test split ratio.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for data split and random baselines.",
    )
    ap.add_argument(
        "--n_random",
        type=int,
        default=50,
        help="Number of random-support baselines per Schelling model.",
    )
    ap.add_argument(
        "--out_csv",
        type=str,
        required=True,
        help="Where to write experiment results CSV.",
    )
    ap.add_argument(
        "--out_predictions_csv",
        type=str,
        default=None,
        help=(
            "Optional wide CSV of per-test-sample predictions: "
            "y_true, schelling, random_0, random_1, ..."
        ),
    )
    ap.add_argument(
        "--ignore-feature-mode",
        action="store_true",
        help="Skip feature_mode compatibility check between checkpoint and token dataset.",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    ds = torch.load(args.dataset_pt, map_location="cpu", weights_only=True)
    X = ds["X"].detach().cpu().numpy()
    y = ds["y"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    meta = ds.get("meta", {})

    scene = meta.get("scene", "social")
    json_in = meta.get("json_in", "")
    answer_mode = meta.get("answer_mode", "answer")
    feature_mode = meta.get("feature_mode", "answer_plus_non_answer")

    run_schelling_transfer_experiments(
        X=X,
        y=y,
        schelling_glob=args.schelling_glob,
        feature_mode=feature_mode,
        test_size=args.test_size,
        seed=args.seed,
        alpha=args.alpha,
        n_random=args.n_random,
        max_iter=args.max_iter,
        tol=args.tol,
        scene=scene,
        json_in=json_in,
        answer_mode=answer_mode,
        out_csv=args.out_csv,
        out_predictions_csv=args.out_predictions_csv,
        ignore_feature_mode=args.ignore_feature_mode,
    )


if __name__ == "__main__":
    main()
