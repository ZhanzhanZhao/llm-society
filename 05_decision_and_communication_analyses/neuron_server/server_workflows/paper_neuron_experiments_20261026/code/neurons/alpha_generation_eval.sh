#!/usr/bin/env bash
# Held-out eval/test settings (disjoint seed from train set).
set -euo pipefail

python schelling_generate_settings.py \
  --out_jsonl data/schelling_settings_1000_50_eval.jsonl \
  --n_settings 1000 \
  --seed 2026 \
  --H 50 \
  --total_pop -1 \
  --digits 3 \
  --allow_stay \
  --no_allow_overfull \
  --init_var 0.7 \
  --require_altruistic_option
