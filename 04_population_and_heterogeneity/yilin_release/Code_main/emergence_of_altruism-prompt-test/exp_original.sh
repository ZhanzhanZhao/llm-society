#!/usr/bin/env bash
# Original paper simulation: full observation, optional BBS, no visibility/deception.
set -euo pipefail
cd "$(dirname "$0")"

MODELS=(
  # Altruistic Optimizers
  # deepseek-reasoner
  # gemini-2.5-pro
  # qwen2.5-32b-instruct
  # qwen3-8b
  # Adaptive Egoists
  # qwen3-32b
  # o3-mini
  # glm-4.7
  # claude-sonnet-4-6
  gpt-5.6-luna
  gpt-5.6-terra
  gpt-5.6-sol
  claude-opus-4-8
)

CONDITIONS=(no_bbs with_bbs)
# CONDITIONS=(no_bbs with_bbs)

VARIANCES=(0.7)
# GSD 0/1/2 — original mode only (1 = paper baseline; gsd1 folders have no _gsd suffix)
GSD_LEVELS=(1)
# GSD_LEVELS=(0 1 2)
# Uncomment to sweep seeds in parallel (writes seed{N}/ subfolders)
RANDOM_SEEDS=(42)

echo "Mode         : original"
echo "Models       : ${MODELS[*]}"
echo "Conditions   : ${CONDITIONS[*]}"
echo "Variances    : ${VARIANCES[*]}"
echo "GSD levels   : ${GSD_LEVELS[*]}"
echo

SEED_ARGS=()
if [[ -n "${RANDOM_SEEDS+x}" ]]; then
  echo "Random seeds : ${RANDOM_SEEDS[*]}"
  SEED_ARGS=(--seeds "${RANDOM_SEEDS[@]}")
fi

python run_pipeline.py \
  --mode original \
  --models "${MODELS[@]}" \
  --conditions "${CONDITIONS[@]}" \
  --variances "${VARIANCES[@]}" \
  --gsd-levels "${GSD_LEVELS[@]}" \
  --skip-llm-judge \
  "${SEED_ARGS[@]}"

echo
echo "All original-mode sweeps finished."
