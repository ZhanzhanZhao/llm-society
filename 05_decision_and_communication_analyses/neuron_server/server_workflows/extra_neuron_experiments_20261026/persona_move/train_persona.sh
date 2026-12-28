#!/usr/bin/env bash
# Scheme A pipeline: persona jsonl -> CETT -> thinking features -> L1 model
set -euo pipefail

JSONL_IN="${JSONL_IN:-data/persona_pairs.jsonl}"
CETT_DIR="${CETT_DIR:-/workspace/data/cett_persona_qwen3}"
DATASET_PT="${DATASET_PT:-/workspace/data/dataset_persona_thinking_qwen3.pt}"
OUT_MODEL="${OUT_MODEL:-pt/qwen3_lr_l1_persona.pt}"
MODEL_PATH="${MODEL_PATH:-/workspace/data/models/Qwen3-8B}"
MODEL_ID="${MODEL_ID:-${MODEL_PATH}}"
C="${C:-10}"

mkdir -p "$(dirname "${OUT_MODEL}")"

echo "[1/3] extract CETT -> ${CETT_DIR}"
python extract_cett.py \
  --jsonl_in "${JSONL_IN}" \
  --out_dir "${CETT_DIR}" \
  --model_path "${MODEL_PATH}" \
  --device auto \
  --layers all \
  --dtype fp16 \
  --print_every 20

echo "[2/3] preprocess thinking CETT -> ${DATASET_PT}"
python preprocess_thinking.py \
  --in_dir "${CETT_DIR}" \
  --jsonl_in "${JSONL_IN}" \
  --out_pt "${DATASET_PT}" \
  --model_path "${MODEL_PATH}" \
  --dtype fp16 \
  --use_memmap

echo "[3/3] train L1 -> ${OUT_MODEL}"
train_args=(
  --dataset_pt "${DATASET_PT}"
  --C "${C}"
  --test_size 0.2
  --out_model "${OUT_MODEL}"
  --model_id "${MODEL_ID}"
)
python train.py "${train_args[@]}"

echo "[Done] persona pipeline -> ${OUT_MODEL}"
