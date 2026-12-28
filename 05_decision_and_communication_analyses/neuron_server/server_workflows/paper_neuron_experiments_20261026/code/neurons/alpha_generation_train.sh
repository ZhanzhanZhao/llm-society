#!/usr/bin/env bash
# Train settings for neuron extraction (Plan A/B). Do not use for alpha eval.
set -euo pipefail

python schelling_generate_settings.py \
  --out_jsonl data/schelling_settings_1000_50.jsonl \
  --n_settings 1000 \
  --seed 42 \
  --H 50 \
  --total_pop -1 \
  --digits 3 \
  --allow_stay \
  --no_allow_overfull \
  --init_var 0.7 \
  --require_altruistic_option
