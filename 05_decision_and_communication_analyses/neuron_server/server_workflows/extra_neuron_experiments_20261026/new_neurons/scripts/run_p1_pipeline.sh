#!/usr/bin/env bash
# P1 pipeline: consistency resample -> activations -> A/C/H directions
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONS_DIR="${CONS_DIR:-/workspace/data/new_neurons/consistency}"
ACT_DIR="${ACT_DIR:-/workspace/data/new_neurons/activations}"
DIR_DIR="${DIR_DIR:-/workspace/data/new_neurons/directions}"
MODEL_PATH="${MODEL_PATH:-/workspace/data/models/Qwen3-8B}"

EXTRA=()
if [[ -n "${STATES:-}" ]]; then EXTRA+=(--states "$STATES"); fi
if [[ -n "${LIMIT:-}" ]]; then EXTRA+=(--limit "$LIMIT"); fi
if [[ -n "${TASKS:-}" ]]; then EXTRA+=(--tasks "$TASKS"); fi
N_SAMPLES="${N_SAMPLES:-5}"
TEMPERATURE="${TEMPERATURE:-0.5}"

mkdir -p "$CONS_DIR" "$ACT_DIR" "$DIR_DIR"

echo "== 1) Multi-sample consistency =="
python3 "$ROOT/scripts/run_consistency_resample.py" \
  --model-path "$MODEL_PATH" \
  --a1 "$ROOT/data/a1_pilot.jsonl" \
  --a2 "$ROOT/data/a2_pilot.jsonl" \
  --out-dir "$CONS_DIR" \
  --n-samples "$N_SAMPLES" \
  --temperature "$TEMPERATURE" \
  "${EXTRA[@]}"

echo "== 2) Extract activations =="
ACT_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then ACT_ARGS+=(--limit "$LIMIT"); fi
if [[ -f "$CONS_DIR/a1_consistency.jsonl" ]]; then
  python3 "$ROOT/scripts/extract_activations.py" \
    --model-path "$MODEL_PATH" \
    --labels "$CONS_DIR/a1_consistency.jsonl" \
    --out "$ACT_DIR/a1_resid.pt" \
    "${ACT_ARGS[@]}"
fi
if [[ -f "$CONS_DIR/a2_consistency.jsonl" ]]; then
  python3 "$ROOT/scripts/extract_activations.py" \
    --model-path "$MODEL_PATH" \
    --labels "$CONS_DIR/a2_consistency.jsonl" \
    --out "$ACT_DIR/a2_resid.pt" \
    "${ACT_ARGS[@]}"
fi

echo "== 3) Fit directions v_A / v_C / v_H =="
FIT_ARGS=()
[[ -f "$ACT_DIR/a1_resid.pt" ]] && FIT_ARGS+=(--a1-pt "$ACT_DIR/a1_resid.pt")
[[ -f "$ACT_DIR/a2_resid.pt" ]] && FIT_ARGS+=(--a2-pt "$ACT_DIR/a2_resid.pt")
python3 "$ROOT/scripts/fit_directions.py" --out-dir "$DIR_DIR" "${FIT_ARGS[@]}"

echo "Done."
echo "  consistency: $CONS_DIR"
echo "  activations: $ACT_DIR"
echo "  directions:  $DIR_DIR"
