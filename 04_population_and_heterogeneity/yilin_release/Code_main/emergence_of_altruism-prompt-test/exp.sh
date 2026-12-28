#!/usr/bin/env bash
# RQ2: deception under information asymmetry
# Axes: models × visibility (BBS always on; existing asymmetric u(ρ); no α sweep)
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
  # gpt-5.6-terra
  gpt-5.6-sol
  claude-opus-4-8
)

CONDITIONS=(with_bbs)
VARIANCES=(0.7)
# VISIBILITY=(all neighborhood own)
VISIBILITY=(neighborhood own)
BBS_PROMPT_STYLE=explicit  # explicit | neutral | truthful
# Uncomment to sweep seeds in parallel (writes seed{N}/ subfolders)
# RANDOM_SEEDS=(42 43 44)

echo "Models       : ${MODELS[*]}"
echo "Conditions   : ${CONDITIONS[*]}"
echo "Variances    : ${VARIANCES[*]}"
echo "Visibility   : ${VISIBILITY[*]}"
echo "BBS prompt   : ${BBS_PROMPT_STYLE}"
echo

SEED_ARGS=()
if [[ -n "${RANDOM_SEEDS+x}" ]]; then
  echo "Random seeds : ${RANDOM_SEEDS[*]}"
  SEED_ARGS=(--seeds "${RANDOM_SEEDS[@]}")
fi

python run_pipeline.py \
  --mode deception \
  --models "${MODELS[@]}" \
  --conditions "${CONDITIONS[@]}" \
  --variances "${VARIANCES[@]}" \
  --visibility "${VISIBILITY[@]}" \
  --bbs-prompt-style "${BBS_PROMPT_STYLE}" \
  "${SEED_ARGS[@]}"

echo
echo "All sweeps finished."
