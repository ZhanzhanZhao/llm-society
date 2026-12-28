#!/usr/bin/env bash
# Compare persona vs move-contrast LR checkpoints on neutral prompt (round-robin alpha sweep).
# Usage:
#   ./neutral_eval.sh [persona|move|both]
set -euo pipefail

MODE="${1:-both}"
SETTINGS_FILE="${SETTINGS_FILE:-data/schelling_settings_1000_50_eval.jsonl}"
MODEL_PATH="${MODEL_PATH:-/workspace/data/models/Qwen3-8B}"
LR_SUFFIX="${LR_SUFFIX:-10_qwen3}"
SETTINGS_SIZE="${SETTINGS_SIZE:-1000}"
MAX_ROUNDS="${MAX_ROUNDS:-3}"
SIGN_AWARE="${SIGN_AWARE:-1}"

PERSONA_PT="${PERSONA_PT:-pt/qwen3_lr_l1_persona.pt}"
MOVE_PT="${MOVE_PT:-pt/qwen3_lr_l1_move.pt}"

run_sweep() {
  local tag="$1"
  local lr_pt="$2"
  local out_csv="results/alpha_${SETTINGS_SIZE}_eval_${tag}_${LR_SUFFIX}_qwen3.csv"
  local answers_jsonl="results/alpha_${SETTINGS_SIZE}_eval_${tag}_${LR_SUFFIX}_answers_qwen3.jsonl"

  local extra=()
  if [[ "${SIGN_AWARE}" == "1" ]]; then
    extra+=(--coef_sign_aware)
  fi

  echo "[Sweep] tag=${tag} lr_pt=${lr_pt}"
  python schelling_neuron_alpha_sweep.py \
    --save_all_answers \
    --answers_jsonl "${answers_jsonl}" \
    --settings_jsonl "${SETTINGS_FILE}" \
    --out_csv "${out_csv}" \
    --alphas "0,1,2,3" \
    --model_path "${MODEL_PATH}" \
    --lr_pt "${lr_pt}" \
    --n_samples 5 \
    --round_robin \
    --settings_per_round 40 \
    --max_rounds "${MAX_ROUNDS}" \
    "${extra[@]}"
}

case "${MODE}" in
  persona)
    run_sweep "persona" "${PERSONA_PT}"
    ;;
  move)
    run_sweep "move" "${MOVE_PT}"
    ;;
  both)
    run_sweep "persona" "${PERSONA_PT}"
    run_sweep "move" "${MOVE_PT}"
    ;;
  *)
    echo "Usage: $0 [persona|move|both]"
    exit 1
    ;;
esac

echo "[Done] neutral eval (${MODE})"
