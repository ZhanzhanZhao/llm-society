#!/usr/bin/env python3
"""Create the CETT v1 preregistration file before confirmation data are viewed."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("cett_v1/protocol.json"))
    parser.add_argument("--analysis-version", default="cett_v1")
    parser.add_argument("--status", default="p0_frozen_before_feasibility")
    parser.add_argument("--a1-task-version", default="a1_cett_v1")
    parser.add_argument("--a2-task-version", default="a2_cett_v1")
    parser.add_argument("--state-split-manifest", default="cett_v1/data/split_manifest.json")
    parser.add_argument("--a1-source", type=Path)
    parser.add_argument("--a2-source", type=Path)
    parser.add_argument("--model", default="/workspace/data/models/Qwen3-8B")
    parser.add_argument("--model-revision", default="local-checkpoint")
    parser.add_argument("--tokenizer-revision", default="local-checkpoint")
    parser.add_argument("--chat-template-hash", required=True)
    args = parser.parse_args()

    protocol = {
        "analysis_version": args.analysis_version,
        "status": args.status,
        "model_checkpoint": args.model,
        "model_revision": args.model_revision,
        "tokenizer_revision": args.tokenizer_revision,
        "chat_template_hash": args.chat_template_hash,
        "source_task_versions": {"A1": args.a1_task_version, "A2": args.a2_task_version},
        "state_split_manifest": args.state_split_manifest,
        "split_ratios": {
            "discovery_train": 0.50,
            "discovery_validation": 0.15,
            "causal_validation": 0.15,
            "final_confirmation": 0.20,
        },
        "decision_position": "last_prompt_token_pre_choice",
        "direct_choice_tokens": ["A", "B"],
        "cett_epsilon": 1e-8,
        "screening_rule": "train-only absolute class-balanced standardized mean difference",
        "screening_candidate_count": 5000,
        "sparse_estimators": ["l1_logistic"],
        "sensitivity_estimators": ["elastic_net_logistic"],
        "regularization_grid": [0.001, 0.01, 0.1, 1.0, 10.0],
        "stability_thresholds": {
            "selection_frequency": 0.70,
            "coefficient_sign_consistency": 0.80,
            "minimum_template_families": 2,
            "minimum_payoff_bins": 2,
            "classifier_random_seeds": [0, 1, 2],
        },
        "primary_K": 32,
        "sensitivity_K": [16, 64],
        "causal_patch_rule": "class-conditional mean replacement plus sign-aware directional shift",
        "patch_strength_grid_validation_only": [-1.0, -0.5, 0.0, 0.5, 1.0],
        "matched_random_count": 20,
        "A1_primary_outcome": "harm_restraint_logit_margin",
        "A2_primary_outcome": "follow_logit_margin",
        "selectivity_controls": [
            "neutral_selfish",
            "no_advice_payoff_max",
            "option_mapping",
            "output_validity",
            "simple_instruction_understanding",
        ],
        "gate_rules": {
            "P0": "tokenizer, decision position, and numeric audits pass",
            "P1": (
                "both natural behavior classes occur in required cells and within each "
                "option-ID stratum; option/order/payoff/template nuisances are explicit covariates"
            ),
            "P3": "stable held-out sparse selection above permutation baseline",
            "P4": "bidirectional natural patching stronger than matched random",
            "P5": "frozen effect replicates once on fresh confirmation states",
            "P7": "within-construct effects exceed cross-effects",
            "P8": "frozen single-step Schelling transfer passes before multiseed runs",
        },
        "schelling_seeds": {"status": "must_be_frozen_before_P8_and_before_viewing_new_outcomes", "calibration": [], "confirmation": []},
        "stop_rules": {
            "P0": "repair hooks and do not generate formal data",
            "P1": "repair task boundary; do not use class weighting as a substitute",
            "P3": "stop sparse-neuron claim for unstable constructs",
            "P4": "retain probe-level evidence only; do not enter Schelling",
            "P5": "discard the frozen set",
            "P7": "do not claim double dissociation when cross-effects are large",
            "P8": "do not run multiseed social intervention",
            "P9": "do not claim target mechanism when macro changes lack target micro change",
        },
    }
    protocol["nuisance_covariates"] = [
        "positive_option_id",
        "presentation_order",
        "response_order",
        "template_family",
        "group_payoff_gap",
        "private_payoff_gap",
        "endorsements",
        "message_age",
        "message_char_count",
    ]
    protocol["source_files"] = {}
    for name, path in (("A1", args.a1_source), ("A2", args.a2_source)):
        if path is not None:
            protocol["source_files"][name] = {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":"))
    protocol["protocol_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} sha256={protocol['protocol_hash']}")


if __name__ == "__main__":
    main()
