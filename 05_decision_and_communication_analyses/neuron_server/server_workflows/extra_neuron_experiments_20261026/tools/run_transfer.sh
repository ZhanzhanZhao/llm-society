#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ROUTE="${1:?Usage: run_transfer.sh persona|move|move_answer}"
case "$ROUTE" in
  persona) CHECKPOINT=persona_lr_l1_10.pt ;;
  move) CHECKPOINT=move_thinnking_lr_l1_10.pt ;;
  move_answer) CHECKPOINT=move_answer_lr_l1_10.pt ;;
  *) echo "Unknown route: $ROUTE" >&2; exit 2 ;;
esac
RUN_DIR="${RUN_DIR:-$ROOT/runs/${ROUTE}_transfer_$(date +%Y%m%d_%H%M%S)}"
mkdir "$RUN_DIR"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" "$ROOT/cross_task/token_lr_train.py" \
  --dataset_pt "$ROOT/external_data/token_dataset_social_stream_200_qwen3.pt" \
  --schelling_glob "$ROOT/persona_move/pt/$CHECKPOINT" \
  --alpha "${LASSO_ALPHA:-1e-5}" --test_size 0.2 --seed 1234 \
  --n_random "${N_RANDOM:-1000}" --out_csv "$RUN_DIR/results.csv" \
  --out_predictions_csv "$RUN_DIR/predictions.csv"
echo "Results: $RUN_DIR"
