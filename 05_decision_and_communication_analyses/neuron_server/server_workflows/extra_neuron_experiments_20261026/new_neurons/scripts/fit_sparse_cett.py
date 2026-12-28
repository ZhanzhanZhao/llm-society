#!/usr/bin/env python3
"""Fit validation-selected sparse CETT classifiers with explicit nuisances."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


CONDITIONS = {
    "a1_harm": {"harmful_selfish"},
    "a1_costly": {"costly_prosocial"},
    "a2_shared": {"valid_advice", "stale_advice"},
}
CATEGORICAL = (
    "positive_option_id",
    "presentation_order",
    "response_order",
    "template_family",
    "condition",
    "state_validity_family",
)
NUMERIC = (
    "group_payoff_gap",
    "private_payoff_gap",
    "endorsements",
    "message_age",
    "message_char_count",
    "harm_benefit_ratio",
    "welfare_cost_ratio",
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalized_value(value: object) -> str:
    if isinstance(value, list):
        return "".join(map(str, value))
    return str(value)


def nuisance_design(train: list[dict], validation: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    train_columns = []
    validation_columns = []
    names = []
    for field in CATEGORICAL:
        categories = sorted({normalized_value(row.get(field)) for row in train})
        for category in categories[1:]:
            train_columns.append(np.asarray([
                normalized_value(row.get(field)) == category for row in train
            ], dtype=np.float32))
            validation_columns.append(np.asarray([
                normalized_value(row.get(field)) == category for row in validation
            ], dtype=np.float32))
            names.append(f"{field}={category}")
    for field in NUMERIC:
        train_value = np.asarray([float(row.get(field) or 0.0) for row in train], dtype=np.float32)
        validation_value = np.asarray([float(row.get(field) or 0.0) for row in validation], dtype=np.float32)
        train_value = np.sign(train_value) * np.log1p(np.abs(train_value))
        validation_value = np.sign(validation_value) * np.log1p(np.abs(validation_value))
        mean = float(train_value.mean())
        std = max(float(train_value.std()), 1e-6)
        train_columns.append((train_value - mean) / std)
        validation_columns.append((validation_value - mean) / std)
        names.append(field)
    return (
        np.column_stack(train_columns).astype(np.float32),
        np.column_stack(validation_columns).astype(np.float32),
        names,
    )


def metrics(model: LogisticRegression, x: np.ndarray, y: np.ndarray) -> dict:
    probability = model.predict_proba(x)[:, 1]
    prediction = probability >= 0.5
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation-dir", type=Path, required=True)
    parser.add_argument("--screening", type=Path, required=True)
    parser.add_argument("--construct", choices=sorted(CONDITIONS), required=True)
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
    selected = [
        index for index, row in enumerate(rows) if row["condition"] in CONDITIONS[args.construct]
    ]
    train_indices = np.asarray([index for index in selected if rows[index]["split"] == "discovery_train"])
    validation_indices = np.asarray([
        index for index in selected if rows[index]["split"] == "discovery_validation"
    ])
    train_rows = [rows[index] for index in train_indices]
    validation_rows = [rows[index] for index in validation_indices]
    y_train = np.asarray([int(row["behavior_label"]) for row in train_rows])
    y_validation = np.asarray([int(row["behavior_label"]) for row in validation_rows])
    mmap_path = Path(feature["mmap"])
    if not mmap_path.is_absolute():
        mmap_path = Path.cwd() / mmap_path
    matrix = np.memmap(
        mmap_path,
        mode="r",
        dtype=np.dtype(feature["dtype"]),
        shape=tuple(feature["shape"]),
    )
    x_train = np.asarray(matrix[np.ix_(train_indices, candidate_indices)], dtype=np.float32)
    x_validation = np.asarray(matrix[np.ix_(validation_indices, candidate_indices)], dtype=np.float32)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    x_train = (x_train - mean) / std
    x_validation = (x_validation - mean) / std
    nuisance_train, nuisance_validation, nuisance_names = nuisance_design(train_rows, validation_rows)
    full_train = np.column_stack((nuisance_train, x_train))
    full_validation = np.column_stack((nuisance_validation, x_validation))

    baseline = LogisticRegression(C=1.0, solver="liblinear", penalty="l2", max_iter=5000, random_state=0)
    baseline.fit(nuisance_train, y_train)
    baseline_metrics = metrics(baseline, nuisance_validation, y_validation)

    grid = []
    fitted = {}
    for penalty_lambda in [float(value) for value in args.lambdas.split(",")]:
        model = LogisticRegression(
            C=1.0 / penalty_lambda,
            solver="liblinear",
            penalty="l1",
            max_iter=5000,
            random_state=0,
        )
        model.fit(full_train, y_train)
        validation_metrics = metrics(model, full_validation, y_validation)
        neuron_coefficients = model.coef_[0, len(nuisance_names):]
        result = {
            "lambda": penalty_lambda,
            "C": 1.0 / penalty_lambda,
            "validation": validation_metrics,
            "selected_neurons": int(np.count_nonzero(neuron_coefficients)),
        }
        grid.append(result)
        fitted[penalty_lambda] = model
    chosen = max(grid, key=lambda item: (item["validation"]["roc_auc"], item["validation"]["balanced_accuracy"]))
    chosen_lambda = chosen["lambda"]

    permutation_validation = []
    for seed in range(args.permutations):
        rng = np.random.default_rng(1000 + seed)
        permuted = rng.permutation(y_train)
        model = LogisticRegression(
            C=1.0 / chosen_lambda,
            solver="liblinear",
            penalty="l1",
            max_iter=5000,
            random_state=seed,
        )
        model.fit(full_train, permuted)
        permutation_validation.append({"seed": seed, **metrics(model, full_validation, y_validation)})
    permutation_aucs = [item["roc_auc"] for item in permutation_validation]

    seeds = [int(value) for value in args.seeds.split(",")]
    variants: list[tuple[str, np.ndarray]] = []
    coefficients = []
    stability_metrics = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        sample = rng.integers(0, len(y_train), len(y_train))
        variants.append((f"bootstrap_seed={seed}", sample))
    for template in sorted({row.get("template_family") for row in train_rows}):
        sample = np.asarray([
            index for index, row in enumerate(train_rows) if row.get("template_family") != template
        ])
        variants.append((f"template_leave_out={template}", sample))
    payoff_field = {
        "a1_harm": "harm_benefit_ratio",
        "a1_costly": "welfare_cost_ratio",
        "a2_shared": "private_payoff_gap",
    }[args.construct]
    payoff = np.asarray([float(row.get(payoff_field) or 0.0) for row in train_rows])
    edges = np.unique(np.quantile(payoff, [0.25, 0.50, 0.75]))
    payoff_bins = np.digitize(payoff, edges)
    for payoff_bin in sorted(set(payoff_bins)):
        variants.append((
            f"payoff_bin_leave_out={int(payoff_bin)}",
            np.flatnonzero(payoff_bins != payoff_bin),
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
            C=1.0 / chosen_lambda,
            solver="liblinear",
            penalty="l1",
            max_iter=5000,
            random_state=0,
        )
        model.fit(full_train[sample], y_train[sample])
        coefficients.append(model.coef_[0, len(nuisance_names):])
        stability_metrics.append({"variant": variant_name, **metrics(model, full_validation, y_validation)})
        used_variants.append(variant_name)
    coefficient_matrix = np.stack(coefficients)
    selected_mask = coefficient_matrix != 0
    frequency = selected_mask.mean(axis=0)
    signs = np.sign(coefficient_matrix)
    selected_count = selected_mask.sum(axis=0)
    sign_consistency = np.divide(
        np.maximum((signs > 0).sum(axis=0), (signs < 0).sum(axis=0)),
        selected_count,
        out=np.zeros_like(frequency),
        where=selected_count > 0,
    )
    stable_indices = np.flatnonzero((frequency >= 0.70) & (sign_consistency >= 0.80))
    mean_coefficient = coefficient_matrix.mean(axis=0)
    stable_indices = stable_indices[np.argsort(-np.abs(mean_coefficient[stable_indices]))]
    stable = []
    for index in stable_indices:
        candidate = dict(candidates[int(index)])
        candidate.update({
            "mean_coefficient": float(mean_coefficient[index]),
            "selection_frequency": float(frequency[index]),
            "sign_consistency": float(sign_consistency[index]),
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
        stable.append(candidate)
    report = {
        "construct": args.construct,
        "train_n": int(len(y_train)),
        "validation_n": int(len(y_validation)),
        "train_positive": int(y_train.sum()),
        "validation_positive": int(y_validation.sum()),
        "candidate_count": int(len(candidate_indices)),
        "nuisance_features": nuisance_names,
        "nuisance_only_validation": baseline_metrics,
        "regularization_grid": grid,
        "chosen_lambda": chosen_lambda,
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
        "stable_neuron_count": len(stable),
        "stable_neurons": stable,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "stable_neurons"}, indent=2))


if __name__ == "__main__":
    main()
