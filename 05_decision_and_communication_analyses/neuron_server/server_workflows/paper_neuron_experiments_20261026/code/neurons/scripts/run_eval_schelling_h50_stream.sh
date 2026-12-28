#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_DIR="${OUT_DIR:-/workspace/data/neurons/eval_schelling_h50}"
mkdir -p "$OUT_DIR"

N_SETTINGS="${N_SETTINGS:-200}"
SEED="${SEED:-2026}"

python scripts/eval_schelling_neuron_stream.py \
  --out-jsonl "${OUT_DIR}/h50_stream_n${N_SETTINGS}_seed${SEED}.jsonl" \
  --H 50 \
  --n-settings "$N_SETTINGS" \
  --seed "$SEED" \
  --temperature 1.0 \
  --top-p 0.9 \
  --top-k 50 \
  --max-new-tokens 80 \
  --require-altruistic-option \
  --lr-pt pt/qwen3_lr_l1_10.pt \
  --model-path /workspace/data/models/Qwen3-8B \
  --print-every "${PRINT_EVERY:-1}"
