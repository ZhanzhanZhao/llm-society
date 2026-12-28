#!/usr/bin/env bash
# Alpha sweep on held-out eval settings (neutral prompt).
#
# Usage:
#   ./alpha.sh <lr_suffix> <settings_size>              # Scheme B move (default)
#   ./alpha.sh move <lr_suffix> <settings_size>
#   ./alpha.sh persona <lr_suffix> <settings_size>
#   ./alpha.sh move_answer <lr_suffix> <settings_size>
#
# Examples:
#   ./alpha.sh 10 1000
#   ./alpha.sh move 10 1000
#   LR_PT=pt/custom.pt ./alpha.sh 10 1000
#
# Eval settings: data/schelling_settings_${SETTINGS_SIZE}_50_eval.jsonl
# Env: LR_PT, SETTINGS_FILE, MODEL_PATH, COEF_SIGN_AWARE (default 1), MAX_ROUNDS (default 3)

set -euo pipefail

SCHEME="move"
if [[ $# -ge 3 && "$1" =~ ^(move|move_answer|persona|qwen3)$ ]]; then
  SCHEME="$1"
  shift
fi

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 [move|move_answer|persona|qwen3] <lr_suffix> <settings_size>"
  echo "Example: $0 10 1000"
  exit 1
fi

LR_SUFFIX="$1"
SETTINGS_SIZE="$2"
SETTINGS_FILE="${SETTINGS_FILE:-data/schelling_settings_${SETTINGS_SIZE}_50_eval.jsonl}"
MODEL_PATH="${MODEL_PATH:-/workspace/data/models/Qwen3-8B}"
COEF_SIGN_AWARE="${COEF_SIGN_AWARE:-1}"
MAX_ROUNDS="${MAX_ROUNDS:-5}"

resolve_lr_pt() {
  if [[ -n "${LR_PT:-}" ]]; then
    echo "${LR_PT}"
    return
  fi
  local candidates=()
  case "${SCHEME}" in
    move)
      candidates=(
        "pt/move_thinnking_lr_l1_${LR_SUFFIX}.pt"
        "pt/move_thinking_lr_l1_${LR_SUFFIX}.pt"
        "pt/qwen3_lr_l1_move.pt"
      )
      ;;
    move_answer)
      candidates=(
        "pt/move_answer_lr_l1_${LR_SUFFIX}.pt"
      )
      ;;
    persona)
      candidates=(
        "pt/qwen3_lr_l1_persona.pt"
        "pt/qwen3_lr_l1_${LR_SUFFIX}.pt"
      )
      ;;
    qwen3)
      candidates=(
        "pt/qwen3_lr_l1_${LR_SUFFIX}.pt"
        "pt/lr_l1_${LR_SUFFIX}.pt"
      )
      ;;
  esac
  local path
  for path in "${candidates[@]}"; do
    if [[ -f "${path}" ]]; then
      echo "${path}"
      return
    fi
  done
  echo "${candidates[0]}"
}

LR_PT="$(resolve_lr_pt)"
TAG="${SCHEME}_${LR_SUFFIX}"
OUT_CSV="results/alpha_${SETTINGS_SIZE}_eval_${TAG}_qwen3.csv"
ANSWERS_JSONL="results/alpha_${SETTINGS_SIZE}_eval_${TAG}_answers_qwen3.jsonl"

mkdir -p results

if [[ ! -f "${SETTINGS_FILE}" ]]; then
  echo "Error: settings file not found: ${SETTINGS_FILE}"
  echo "Run: bash alpha_generation_eval.sh"
  exit 1
fi

if [[ ! -f "${LR_PT}" ]]; then
  echo "Error: LR checkpoint not found: ${LR_PT}"
  echo "Scheme=${SCHEME} suffix=${LR_SUFFIX}"
  echo "Set LR_PT=... to override."
  exit 1
fi

extra=()
if [[ "${COEF_SIGN_AWARE}" == "1" ]]; then
  extra+=(--coef_sign_aware)
fi

echo "[Alpha] scheme=${SCHEME} lr_pt=${LR_PT}"
echo "[Alpha] settings=${SETTINGS_FILE} out_csv=${OUT_CSV}"

python schelling_neuron_alpha_sweep.py \
  --save_all_answers \
  --answers_jsonl "${ANSWERS_JSONL}" \
  --settings_jsonl "${SETTINGS_FILE}" \
  --out_csv "${OUT_CSV}" \
  --alphas "0,1,2,3" \
  --model_path "${MODEL_PATH}" \
  --lr_pt "${LR_PT}" \
  --n_samples 5 \
  --round_robin \
  --settings_per_round 40 \
  --max_rounds "${MAX_ROUNDS}" \
  "${extra[@]}"
