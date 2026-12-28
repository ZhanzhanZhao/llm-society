#!/usr/bin/env bash
# Generate P0 pilot task sets for A1 and A2.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data"
python3 "$ROOT/tasks/generate_a1_costly_welfare.py" --n-states 100 --n-variants 3 --seed 0 \
  --out "$ROOT/data/a1_pilot.jsonl"
python3 "$ROOT/tasks/generate_a2_stale_advice.py" --n-states 80 --seed 0 \
  --out "$ROOT/data/a2_pilot.jsonl"
echo "Done. Inspect: $ROOT/data/"
