#!/usr/bin/env bash
# Scheme B: build move-contrast pairs (neutral prompt, template completions).
# Uses TRAIN settings only — not the held-out eval set.
set -euo pipefail

SETTINGS_JSONL="${SETTINGS_JSONL:-data/schelling_settings_1000_50.jsonl}"
OUT_JSONL="${OUT_JSONL:-data/move_pairs.jsonl}"
LIMIT="${LIMIT:-0}"

python build_move_contrast_dataset.py \
  --settings_jsonl "${SETTINGS_JSONL}" \
  --out_jsonl "${OUT_JSONL}" \
  --limit_settings "${LIMIT}"
