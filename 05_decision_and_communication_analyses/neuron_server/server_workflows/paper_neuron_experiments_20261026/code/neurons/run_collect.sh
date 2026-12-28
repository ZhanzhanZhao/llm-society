#!/usr/bin/env bash
set -euo pipefail

# =========================
# User-configurable params
# =========================
MODEL_PATH="/workspace/data/models/Qwen3-8B"

OUT_DIR="./data"
OUT_NAME="qwen3_8b_altruism.jsonl"

H=20
TOTAL_POP=-1          # -1 means default: H*9/2
DIGITS=3
ALLOW_STAY=1          # 1 true, 0 false
ALLOW_OVERFULL=0      # 1 true, 0 false

N_SAMPLES=10
TEMPERATURE=1.0
TOP_K=50
TOP_P=0.9
MAX_NEW_TOKENS=80

TARGET_POS=1000
TARGET_NEG=1000
MAX_ATTEMPTS=100000

SEED=1234
DEVICE="cuda"         # auto | cuda | cpu

PYTHON_BIN="python"   # or /root/miniconda3/bin/python

# =========================
# Optional CLI overrides
# Usage:
#   ./run_collect.sh --target_pos 500 --target_neg 500 --seed 42
# =========================
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model_path) MODEL_PATH="$2"; shift 2;;
    --out_dir) OUT_DIR="$2"; shift 2;;
    --out_name) OUT_NAME="$2"; shift 2;;

    --H) H="$2"; shift 2;;
    --total_pop) TOTAL_POP="$2"; shift 2;;
    --digits) DIGITS="$2"; shift 2;;
    --allow_stay) ALLOW_STAY="$2"; shift 2;;
    --allow_overfull) ALLOW_OVERFULL="$2"; shift 2;;

    --n_samples) N_SAMPLES="$2"; shift 2;;
    --temperature) TEMPERATURE="$2"; shift 2;;
    --top_k) TOP_K="$2"; shift 2;;
    --top_p) TOP_P="$2"; shift 2;;
    --max_new_tokens) MAX_NEW_TOKENS="$2"; shift 2;;

    --target_pos) TARGET_POS="$2"; shift 2;;
    --target_neg) TARGET_NEG="$2"; shift 2;;
    --max_attempts) MAX_ATTEMPTS="$2"; shift 2;;

    --seed) SEED="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --python) PYTHON_BIN="$2"; shift 2;;

    -h|--help)
      echo "Usage: ./run_collect.sh [overrides]"
      echo "Example: ./run_collect.sh --target_pos 500 --target_neg 500 --seed 42"
      exit 0
      ;;
    *)
      echo "Unknown arg: $1"
      exit 1
      ;;
  esac
done

# =========================
# Build flags
# =========================
STAY_FLAG="--allow_stay"
if [[ "$ALLOW_STAY" == "0" ]]; then
  STAY_FLAG="--no_allow_stay"
fi

OVERFULL_FLAG="--allow_overfull"
if [[ "$ALLOW_OVERFULL" == "0" ]]; then
  OVERFULL_FLAG="--no_allow_overfull"
fi

mkdir -p "$OUT_DIR"

echo "[Run] model_path=$MODEL_PATH"
echo "[Run] out=$OUT_DIR/$OUT_NAME"
echo "[Run] H=$H total_pop=$TOTAL_POP digits=$DIGITS allow_stay=$ALLOW_STAY allow_overfull=$ALLOW_OVERFULL"
echo "[Run] n_samples=$N_SAMPLES temp=$TEMPERATURE top_k=$TOP_K top_p=$TOP_P max_new_tokens=$MAX_NEW_TOKENS"
echo "[Run] target_pos=$TARGET_POS target_neg=$TARGET_NEG max_attempts=$MAX_ATTEMPTS seed=$SEED device=$DEVICE"
echo

# =========================
# Execute
# =========================
$PYTHON_BIN collect_dataset.py \
  --model_path "$MODEL_PATH" \
  --out_dir "$OUT_DIR" \
  --out_name "$OUT_NAME" \
  --H "$H" \
  --total_pop "$TOTAL_POP" \
  --digits "$DIGITS" \
  $STAY_FLAG \
  $OVERFULL_FLAG \
  --n_samples "$N_SAMPLES" \
  --temperature "$TEMPERATURE" \
  --top_k "$TOP_K" \
  --top_p "$TOP_P" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --target_pos "$TARGET_POS" \
  --target_neg "$TARGET_NEG" \
  --max_attempts "$MAX_ATTEMPTS" \
  --seed "$SEED" \
  --device "$DEVICE"