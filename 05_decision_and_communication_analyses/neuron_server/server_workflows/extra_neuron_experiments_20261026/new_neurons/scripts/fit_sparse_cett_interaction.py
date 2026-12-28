#!/usr/bin/env python3
"""Fit the preregistered A2 shared plus stale-interaction sparse model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from fit_sparse_cett import load_jsonl, metrics, nuisance_design


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation-dir", type=Path, required=True)
    parser.add_argument("--screening", type=Path, required=True)
    parser.add_argument("--lambdas", default="0.001,0.01,0.1,1,10")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--permutations", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    feature = json.loads((args.activation_dir / "feature_index.json").read_text(encoding="utf-8"))
    rows = load_jsonl(args.activation_dir / "sample_index.jsonl")
    screening = json.loads(args.screening.read_text(encoding="utf-8"))
    candidates = screening["candidates"]
    candidate_indices = np.asarray([item["feature_index"] for item in candidates], dtype=np.int64)
    selected = [index for index, row in enumerate(rows) if row["condition"] in {"valid_advice", "stale_advice"}]
    train_indices = np.asarray([index for index in selected if rows[index]["split"] == "discovery_train"])
    validation_indices = np.asarray([
        index for index in selected if rows[index]["split"] == "discovery_validation"
    ])
    train_rows = [rows[index] for index in train_indices]
    validation_rows = [rows[index] for index in validation_indices]
    y_train = np.asarray([int(row["behavior_label"]) for row in train_rows])
    y_validation = np.asarray([int(row["behavior_label"]) for row in validation_rows])
    stale_train = np.asarray([row["condition"] == "stale_advice" for row in train_rows], dtype=np.float32)
    stale_validation = np.asarray([
        row["condition"] == "stale_advice" for row in validation_rows
    ], dtype=np.float32)

    mmap_path = Path(feature["mmap"])
    if not mmap_path.is_absolute():
        mmap_path = Path.cwd() / mmap_path
    matrix = np.memmap(
        mmap_path, mode="r", dtype=np.dtype(feature["dtype"]), shape=tuple(feature["shape"])
    )
    x_train = np.asarray(matrix[np.ix_(train_indices, candidate_indices)], dtype=np.float32)
    x_validation = np.asarray(matrix[np.ix_(validation_indices, candidate_indices)], dtype=np.float32)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    x_train = (x_train - mean) / std
    x_validation = (x_validation - mean) / std
    nuisance_train, nuisance_validation, nuisance_names = nuisance_design(train_rows, validation_rows)
    full_train = np.column_stack((nuisance_train, x_train, x_train * stale_train[:, None]))
    full_validation = np.column_stack((
        nuisance_validation,
        x_validation,
        x_validation * stale_validation[:, None],
    ))
    offset = len(nuisance_names)
    width = len(candidate_indices)

    grid = []
    for penalty_lambda in [float(value) for value in args.lambdas.split(",")]:
        model = LogisticRegression(
            C=1.0 / penalty_lambda,
            solver="liblinear",
            penalty="l1",
            max_iter=5000,
            random_state=0,
        )
        model.fit(full_train, y_train)
        coefficient = model.coef_[0]
        grid.append({
            "lambda": penalty_lambda,
            "C": 1.0 / penalty_lambda,
            "validation": metrics(model, full_validation, y_validation),
            "selected_shared": int(np.count_nonzero(coefficient[offset:offset + width])),
            "selected_interactions": int(np.count_nonzero(coefficient[offset + width:])),
        })
    chosen = max(grid, key=lambda item: (
        item["validation"]["roc_auc"], item["validation"]["balanced_accuracy"]
    ))
    permutation_validation = []
    for seed in range(args.permutations):
        rng = np.random.default_rng(2000 + seed)
        model = LogisticRegression(
            C=1.0 / chosen["lambda"], solver="liblinear", penalty="l1", max_iter=5000,
            random_state=seed,
        )
        model.fit(full_train, rng.permutation(y_train))
        permutation_validation.append({"seed": seed, **metrics(model, full_validation, y_validation)})
    permutation_aucs = [item["roc_auc"] for item in permutation_validation]

    seeds = [int(value) for value in args.seeds.split(",")]
    variants: list[tuple[str, np.ndarray]] = []
    beta = []
    gamma = []
    stability_metrics = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        variants.append((f"bootstrap_seed={seed}", rng.integers(0, len(y_train), len(y_train))))
    for template in sorted({row.get("template_family") for row in train_rows}):
        variants.append((
            f"template_leave_out={template}",
            np.asarray([
                index for index, row in enumerate(train_rows) if row.get("template_family") != template
            ]),
        ))
    payoff = np.asarray([float(row.get("private_payoff_gap") or 0.0) for row in train_rows])
    payoff_bins = np.digitize(payoff, np.unique(np.quantile(payoff, [0.25, 0.50, 0.75])))
    for payoff_bin in sorted(set(payoff_bins)):
        variants.append((
            f"payoff_bin_leave_out={int(payoff_bin)}", np.flatnonzero(payoff_bins != payoff_bin)
        ))
    for option in sorted({row["positive_option_id"] for row in train_rows}):
        variants.append((
            f"mapping_only={option}",
            np.asarray([
                index for index, row in enumerate(train_rows) if row["positive_option_id"] == option
            ]),
        ))
    used_variants = []
    for variant_name, sample in variants:
        if len(np.unique(y_train[sample])) != 2:
            continue
        model = LogisticRegression(
            C=1.0 / chosen["lambda"],
            solver="liblinear",
            penalty="l1",
            max_iter=5000,
            random_state=0,
        )
        model.fit(full_train[sample], y_train[sample])
        coefficient = model.coef_[0]
        beta.append(coefficient[offset:offset + width])
        gamma.append(coefficient[offset + width:])
        stability_metrics.append({"variant": variant_name, **metrics(model, full_validation, y_validation)})
        used_variants.append(variant_name)

    def stable(values: list[np.ndarray]) -> list[dict]:
        coefficient = np.stack(values)
        selected_mask = coefficient != 0
        frequency = selected_mask.mean(axis=0)
        signs = np.sign(coefficient)
        selected_count = selected_mask.sum(axis=0)
        consistency = np.divide(
            np.maximum((signs > 0).sum(axis=0), (signs < 0).sum(axis=0)),
            selected_count,
            out=np.zeros_like(frequency),
            where=selected_count > 0,
        )
        mean_coefficient = coefficient.mean(axis=0)
        indices = np.flatnonzero((frequency >= 0.70) & (consistency >= 0.80))
        indices = indices[np.argsort(-np.abs(mean_coefficient[indices]))]
        output = []
        for index in indices:
            item = dict(candidates[int(index)])
            item.update({
                "mean_coefficient": float(mean_coefficient[index]),
                "selection_frequency": float(frequency[index]),
                "sign_consistency": float(consistency[index]),
                "template_leave_out_coverage": int(sum(
                    selected_mask[position, index]
                    for position, name in enumerate(used_variants)
                    if name.startswith("template_leave_out=")
                )),
                "payoff_leave_out_coverage": int(sum(
                    selected_mask[position, index]
                    for position, name in enumerate(used_variants)
                    if name.startswith("payoff_bin_leave_out=")
                )),
                "mapping_split_coverage": int(sum(
                    selected_mask[position, index]
                    for position, name in enumerate(used_variants)
                    if name.startswith("mapping_only=")
                )),
            })
            output.append(item)
        return output

    stable_shared = stable(beta)
    stable_interactions = stable(gamma)
    report = {
        "construct": "a2_interaction",
        "train_n": int(len(y_train)),
        "validation_n": int(len(y_validation)),
        "candidate_count": width,
        "nuisance_features": nuisance_names,
        "regularization_grid": grid,
        "chosen_lambda": chosen["lambda"],
        "chosen_validation": chosen["validation"],
        "permutation_validation": permutation_validation,
        "permutation_summary": {
            "n": len(permutation_aucs),
            "mean_roc_auc": float(np.mean(permutation_aucs)),
            "max_roc_auc": float(np.max(permutation_aucs)),
            "empirical_p_roc_auc": float(
                (1 + sum(value >= chosen["validation"]["roc_auc"] for value in permutation_aucs))
                / (1 + len(permutation_aucs))
            ),
        },
        "stability_validation": stability_metrics,
        "stability_variant_count": len(used_variants),
        "stability_thresholds": {"selection_frequency": 0.70, "sign_consistency": 0.80},
        "stable_shared_count": len(stable_shared),
        "stable_interaction_count": len(stable_interactions),
        "stable_shared_neurons": stable_shared,
        "stable_interaction_neurons": stable_interactions,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        key: value for key, value in report.items()
        if key not in {"stable_shared_neurons", "stable_interaction_neurons"}
    }, indent=2))


if __name__ == "__main__":
    main()
