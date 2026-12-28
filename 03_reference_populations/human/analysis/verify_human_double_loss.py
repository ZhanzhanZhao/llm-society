"""Independent check with the clipped utility expression used by the human backend."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/human_double_loss_statistics_2026-10-19.json"


def main():
    result = json.loads(RESULT.read_text())
    checked = 0
    counts = Counter()
    max_error = 0.0
    for session in result["sessions"]:
        source = ROOT / "data" / session["source"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == session["source_sha256"]
        rows = list(csv.DictReader(source.open(encoding="utf-8-sig")))
        session_counts = Counter()
        directed = 0
        opportunities = 0
        for action in session["actions"]:
            row = rows[action["source_csv_line"] - 2]
            assert row["student_id"] != "SYSTEM_RESET"
            before = np.fromstring(row["occupied"].strip("[]"), sep=" ").astype(int)
            assert before.tolist() == action["p_before"]
            c, t = int(row["from_idx"]), int(row["to_idx"])

            def u(n):
                rho = np.clip(np.asarray(n, dtype=float) / 22, 1e-6, 1 - 1e-6)
                return np.where(rho <= 0.5, 2 * rho, 1.5 - rho)

            def deltas(target):
                if target == c:
                    return 0.0, 0.0
                after = before.copy()
                after[c] -= 1
                after[target] += 1
                ds = float(u(after[target]) - u(before[c]))
                # Two affected blocks only, independent of full-state welfare summation.
                dc = float(
                    after[c] * u(after[c]) + after[target] * u(after[target])
                    - before[c] * u(before[c]) - before[target] * u(before[target])
                )
                return ds, dc

            ds, dc = deltas(t)
            max_error = max(max_error, abs(ds - action["d_self"]), abs(dc - action["d_collective"]))
            assert abs(ds - action["d_self"]) < 5e-5
            assert abs(dc - action["d_collective"]) < 5e-5
            tol = 5e-5
            typ = (
                "stay" if c == t else
                "lose_lose" if ds < -tol and dc < -tol else
                "altruistic" if ds < -tol and dc > tol else
                "egoistic" if ds > tol and dc < -tol else
                "win_win" if ds > tol and dc > tol else
                "neutral"
            )
            assert typ == action["type"]
            fill = c != t and before[t] < 11 and before[c] > before[t]
            assert fill == action["fill_toward_sparser"]
            directed += typ == "lose_lose" and fill
            any_fill = False
            for b in range(9):
                if b == c or before[b] >= 22:
                    continue
                ss, vv = deltas(b)
                any_fill |= (
                    ss < -tol and vv < -tol and before[b] < 11 and before[c] > before[b]
                )
            opportunities += any_fill
            session_counts[typ] += 1
            checked += 1
        assert session_counts == Counter(session["all"]["types"])
        assert directed == session["all"]["lose_lose_fill"]
        assert opportunities == session["all"]["lose_lose_fill_opportunities"]
        counts.update(session_counts)
    assert checked == 523
    print(json.dumps({
        "decisions_independently_verified": checked,
        "move_categories": counts,
        "maximum_clipped_vs_exact_gain_difference": max_error,
        "input_sha256_verified": True,
        "session_counts_and_opportunities_match": True,
    }, indent=2))


if __name__ == "__main__":
    main()
