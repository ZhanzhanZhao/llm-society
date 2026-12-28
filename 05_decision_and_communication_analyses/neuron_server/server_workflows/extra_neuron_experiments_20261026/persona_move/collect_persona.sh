#!/usr/bin/env bash
# Scheme A: prosocial vs egoist persona pairs.
# Uses TRAIN settings only — not the held-out eval set.
set -euo pipefail

SETTINGS_JSONL="${SETTINGS_JSONL:-data/schelling_settings_1000_50.jsonl}"
OUT_JSONL="${OUT_JSONL:-data/persona_pairs.jsonl}"
MODEL_PATH="${MODEL_PATH:-/workspace/data/models/Qwen3-8B}"
LIMIT="${LIMIT:-0}"

python collect_persona_dataset.py \
  --settings_jsonl "${SETTINGS_JSONL}" \
  --out_jsonl "${OUT_JSONL}" \
  --model_path "${MODEL_PATH}" \
  --limit_settings "${LIMIT}" \
  --max_retries 3 \
  --resume
