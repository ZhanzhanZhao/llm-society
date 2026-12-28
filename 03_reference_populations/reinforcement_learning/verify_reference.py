"""Verify the saved primary trajectories and the aggregation used for the RL benchmark."""
import hashlib
import json
import math
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parent / "Code_modification" / "marl_benchmark"


def main():
    selfish = 1 / (1 + math.sqrt(1 / 3))
    policy_recovery, policy_alpha = [], []
    for seed in range(42, 52):
        cases = BASE / "results" / f"seed{seed}" / "evaluation" / "matched_greedy"
        recovery, alpha = [], []
        for turn_seed in range(42, 53):
            case = json.loads((cases / f"case{turn_seed}_metrics.json").read_text())
            raw = BASE / case["raw_trajectory"]
            assert hashlib.sha256(raw.read_bytes()).hexdigest() == case["raw_sha256"], raw
            assert (case["training_seed"], case["evaluation_seed"]) == (seed, turn_seed)
            eta = case["macro"]["poa"]
            recovery.append((eta - selfish) / (1 - selfish))
            alpha.append(case["alpha_fit"]["alpha"])
        policy_recovery.append(statistics.mean(recovery))
        policy_alpha.append(statistics.mean(alpha))
    reference = json.loads((BASE / "benchmark_results.json").read_text())["suites"]["matched_greedy"]
    expected = (reference["macro"]["poa"]["mean"] - selfish) / (1 - selfish)
    assert math.isclose(statistics.mean(policy_recovery), expected, abs_tol=1e-8)
    assert round(statistics.mean(policy_alpha), 3) == 0.126
    for label, values in (("Recovery", policy_recovery), ("Fitted alpha", policy_alpha)):
        print(f"{label}: {statistics.mean(values):.4f} (SD {statistics.stdev(values):.4f})")
    print("Verified 110 trajectory checksums and 10 policy averages.")


if __name__ == "__main__":
    main()
