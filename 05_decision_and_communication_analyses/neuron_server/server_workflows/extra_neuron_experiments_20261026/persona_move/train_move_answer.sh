#!/usr/bin/env bash
# Scheme B (move answer): reuse existing CETT, aggregate move_to_block tokens, move-based labels.
# Train L1 separately on another machine (see train.py usage below).
set -euo pipefail

JSONL_IN="${JSONL_IN:-data/move_pairs.jsonl}"
CETT_DIR="${CETT_DIR:-/workspace/data/cett_move_qwen3}"
DATASET_PT="${DATASET_PT:-/workspace/data/dataset_move_answer_qwen3.pt}"
MODEL_PATH="${MODEL_PATH:-/workspace/data/models/Qwen3-8B}"
ANSWER_SPAN="${ANSWER_SPAN:-move}"
LABEL_BY="${LABEL_BY:-move_sacrifice}"

echo "[preprocess] CETT (${ANSWER_SPAN} span, label_by=${LABEL_BY}) -> ${DATASET_PT}"
python preprocess_thinking.py \
  --in_dir "${CETT_DIR}" \
  --jsonl_in "${JSONL_IN}" \
  --out_pt "${DATASET_PT}" \
  --model_path "${MODEL_PATH}" \
  --dtype fp16 \
  --use_memmap \
  --answer_span "${ANSWER_SPAN}" \
  --label_by "${LABEL_BY}"

echo "[Done] dataset -> ${DATASET_PT}"
echo "[Train elsewhere] python train.py --dataset_pt ${DATASET_PT} --C 10 --out_model pt/move_answer_lr_l1_10.pt --model_id ${MODEL_PATH}"
