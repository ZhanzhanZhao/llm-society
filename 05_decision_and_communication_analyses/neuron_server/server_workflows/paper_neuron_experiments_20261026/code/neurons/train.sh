#!/usr/bin/env bash
set -euo pipefail

: "${1:?usage: bash train.sh <C>}"

dataset_pt="${DATASET_PT:-/workspace/data/dataset_qwen3.pt}"
out_model="${OUT_MODEL:-pt/qwen3_lr_l1_$1.pt}"

args=(
  --dataset_pt "$dataset_pt"
  --C "$1"
  --test_size 0.2
  --out_model "$out_model"
)
if [[ -n "${MODEL_ID:-}" ]]; then
  args+=(--model_id "$MODEL_ID")
fi

python train.py "${args[@]}"
