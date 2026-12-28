#!/usr/bin/env bash
set -euo pipefail

# Override these variables per model, e.g.
# DATASET_PT=token_dataset_social_qwen3_stream_200.pt bash token_train.sh 10 1e-5
# SCHELLING_GLOB='pt/qwen3_lr_l1_10.pt' bash token_train.sh 10 1e-5
: "${1:?usage: bash token_train.sh <C> <lasso_alpha>}"
: "${2:?usage: bash token_train.sh <C> <lasso_alpha>}"

dataset_pt="${DATASET_PT:-token_dataset_social_stream_200_qwen3.pt}"
# schelling_glob="${SCHELLING_GLOB:-pt/move_thinnking_lr_l1_$1.pt}"
# out_csv="${OUT_CSV:-nature/move_social_200_$1_$2.csv}"
# out_predictions_csv="${OUT_PREDICTIONS_CSV:-nature/move_social_200_${1}_${2}_predictions.csv}"

python token_lr_train.py \
      --dataset_pt "$dataset_pt" \
      --schelling_glob "$2" \
      --alpha "$1" \
      --test_size 0.2 \
      --seed 1234 \
      --n_random 1000 \
      --out_csv "$3" \
      ${OUT_PREDICTIONS_CSV:+--out_predictions_csv "$OUT_PREDICTIONS_CSV"}
