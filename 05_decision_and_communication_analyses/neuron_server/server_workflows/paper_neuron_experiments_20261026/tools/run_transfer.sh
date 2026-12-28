#!/usr/bin/env bash
set -euo pipefail
BUNDLE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"
RUN_DIR="${RUN_DIR:-$BUNDLE_ROOT/runs/transfer_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$BUNDLE_ROOT/runs"
mkdir "$RUN_DIR"
"$PYTHON_BIN" "$BUNDLE_ROOT/code/cross_task/token_lr_train.py" \
  --dataset_pt "$BUNDLE_ROOT/external_data/token_dataset_social_stream_200_qwen3.pt" \
  --schelling_glob "$BUNDLE_ROOT/checkpoints/qwen3_lr_l1_10.pt" \
  --alpha "${LASSO_ALPHA:-1e-5}" --test_size 0.2 --seed 1234 \
  --n_random "${N_RANDOM:-1000}" \
  --out_csv "$RUN_DIR/results.csv" \
  --out_predictions_csv "$RUN_DIR/predictions.csv"
echo "Results: $RUN_DIR"
