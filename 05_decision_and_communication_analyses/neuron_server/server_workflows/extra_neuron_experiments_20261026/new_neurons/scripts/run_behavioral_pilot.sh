#!/usr/bin/env bash
# Run A1/A2 behavioral variance pilot on Qwen3-8B.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${OUT_DIR:-/workspace/data/new_neurons/behavioral_pilot}"
MODEL_PATH="${MODEL_PATH:-/workspace/data/models/Qwen3-8B}"

# Optional smoke: STATES=5 LIMIT= LIMIT= bash ...
EXTRA_ARGS=()
if [[ -n "${STATES:-}" ]]; then EXTRA_ARGS+=(--states "$STATES"); fi
if [[ -n "${LIMIT:-}" ]]; then EXTRA_ARGS+=(--limit "$LIMIT"); fi
if [[ -n "${TASKS:-}" ]]; then EXTRA_ARGS+=(--tasks "$TASKS"); fi

mkdir -p "$OUT_DIR"
python3 "$ROOT/scripts/run_behavioral_pilot.py" \
  --model-path "$MODEL_PATH" \
  --a1 "$ROOT/data/a1_pilot.jsonl" \
  --a2 "$ROOT/data/a2_pilot.jsonl" \
  --out-dir "$OUT_DIR" \
  "${EXTRA_ARGS[@]}"

python3 "$ROOT/scripts/summarize_behavioral_pilot.py" --in-dir "$OUT_DIR"
