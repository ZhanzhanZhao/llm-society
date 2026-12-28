#!/usr/bin/env bash
set -euo pipefail
BUNDLE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"
SIM_ROOT="$BUNDLE_ROOT/code/neurons/emergence_of_altruism"
RUN_DIR="${RUN_DIR:-$BUNDLE_ROOT/runs/social_$(date +%Y%m%d_%H%M%S)}"
read -r -a ALPHA_VALUES <<< "${LAMBDAS:-0 1 2 3}"
read -r -a SEED_VALUES <<< "${SEEDS:-43 44}"
mkdir -p "$BUNDLE_ROOT/runs"
mkdir "$RUN_DIR"
cp "$SIM_ROOT/config.yaml" "$RUN_DIR/config.yaml"
ln -s "$SIM_ROOT/agent_initialization" "$RUN_DIR/agent_initialization"
cd "$RUN_DIR"
"$PYTHON_BIN" "$SIM_ROOT/run_pipeline.py" \
  --models Qwen/Qwen3-8B --platforms local_qwen_alpha \
  --conditions with_bbs --variances 0.7 \
  --alphas "${ALPHA_VALUES[@]}" --random_seeds "${SEED_VALUES[@]}" \
  --local_model_path "$BUNDLE_ROOT/external_data/Qwen3-8B" \
  --local_lr_pt "$BUNDLE_ROOT/checkpoints/qwen3_lr_l1_10.pt" \
  --local_temperature "${TEMPERATURE:-1}" --local_max_new_tokens "${MAX_NEW_TOKENS:-400}" \
  --max_steps "${MAX_STEPS:-5}" --skip_llm_judge
echo "Results: $RUN_DIR"
