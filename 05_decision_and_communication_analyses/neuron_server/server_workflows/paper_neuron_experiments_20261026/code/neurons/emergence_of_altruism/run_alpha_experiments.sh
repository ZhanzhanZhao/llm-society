#!/usr/bin/env bash
set -u

# Run an alpha grid as one pipeline experiment root.

MODELS="${MODELS:-Qwen/Qwen3-8B}"
LOCAL_MODEL_PATH="${LOCAL_MODEL_PATH:-/workspace/data/models/Qwen3-8B}"
CONDITIONS="${CONDITIONS:-with_bbs}"
# VARIANCES="${VARIANCES:-random 0.7}"
VARIANCES="${VARIANCES:-0.7}"
MAX_STEPS="${MAX_STEPS:-5}"
LOCAL_MAX_NEW_TOKENS="${LOCAL_MAX_NEW_TOKENS:-400}"
LOCAL_TEMPERATURE="${LOCAL_TEMPERATURE:-1}"
LOCAL_LR_PT="${LOCAL_LR_PT:-pt/qwen3_lr_l1_10.pt}"
LOCAL_PARSE_MAX_ATTEMPTS="${LOCAL_PARSE_MAX_ATTEMPTS:-3}"
LOCAL_PARSE_MAX_NEW_TOKENS_CAP="${LOCAL_PARSE_MAX_NEW_TOKENS_CAP:-${LOCAL_MAX_NEW_TOKENS}}"
# EARLY_STOP_UNIFORM_DENSITY="${EARLY_STOP_UNIFORM_DENSITY:-1}"
EARLY_STOP_UNIFORM_DENSITY="${EARLY_STOP_UNIFORM_DENSITY:-0}"
SKIP_LLM_JUDGE="${SKIP_LLM_JUDGE:-1}"
# Decision-order RNG: engine uses random_seed + step each round.
# Supports multiple seeds (space or comma separated), e.g. "43 44 45" or "43,44,45".
RANDOM_SEEDS_RAW="${RANDOM_SEED:-43 44 45 46 47 48 49 50 51}"

# Alpha grid (customize via ALPHAS env if needed).
# Examples:
#   ALPHAS="0 0.5 1 1.5 2 2.5 3.0"
#   ALPHAS="0,0.5,1,1.5,2,2.5,3.0"
ALPHAS_RAW="${ALPHAS:-0,1,2,3}"

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${ROOT_DIR}/logs_alpha_runs"
mkdir -p "${LOG_DIR}"

IFS=', ' read -r -a ALPHAS <<< "${ALPHAS_RAW}"
IFS=', ' read -r -a RANDOM_SEEDS <<< "${RANDOM_SEEDS_RAW}"

echo "[INFO] Root dir: ${ROOT_DIR}"
echo "[INFO] Logs dir: ${LOG_DIR}"
echo "[INFO] Models: ${MODELS}"
echo "[INFO] local_model_path: ${LOCAL_MODEL_PATH}"
echo "[INFO] Conditions: ${CONDITIONS}"
echo "[INFO] Variances: ${VARIANCES}"
echo "[INFO] Max steps: ${MAX_STEPS}"
echo "[INFO] local_max_new_tokens: ${LOCAL_MAX_NEW_TOKENS}"
echo "[INFO] local_temperature: ${LOCAL_TEMPERATURE}"
echo "[INFO] local_lr_pt: ${LOCAL_LR_PT}"
echo "[INFO] local_parse_max_attempts: ${LOCAL_PARSE_MAX_ATTEMPTS}"
echo "[INFO] local_parse_max_new_tokens_cap: ${LOCAL_PARSE_MAX_NEW_TOKENS_CAP}"
echo "[INFO] early_stop_uniform_density: ${EARLY_STOP_UNIFORM_DENSITY}"
echo "[INFO] skip_llm_judge: ${SKIP_LLM_JUDGE}"
echo "[INFO] random_seeds: ${RANDOM_SEEDS[*]}"
echo "[INFO] Alphas: ${ALPHAS[*]}"
echo

cd "${ROOT_DIR}" || exit 1

ts="$(date +%Y%m%d_%H%M%S)"
log_file="${LOG_DIR}/alpha_grid_${ts}.log"

echo "=================================================="
echo "[RUN] alphas=${ALPHAS[*]} seeds=${RANDOM_SEEDS[*]} | log=${log_file}"
echo "=================================================="

PIPELINE_ARGS=(
  --models ${MODELS}
  --conditions ${CONDITIONS}
  --variances ${VARIANCES}
  --alphas "${ALPHAS[@]}"
  --random_seeds "${RANDOM_SEEDS[@]}"
  --local_model_path "${LOCAL_MODEL_PATH}"
  --local_lr_pt "${LOCAL_LR_PT}"
  --max_steps "${MAX_STEPS}"
  --local_max_new_tokens "${LOCAL_MAX_NEW_TOKENS}"
  --local_temperature "${LOCAL_TEMPERATURE}"
  --local_parse_max_attempts "${LOCAL_PARSE_MAX_ATTEMPTS}"
  --local_parse_max_new_tokens_cap "${LOCAL_PARSE_MAX_NEW_TOKENS_CAP}"
)

case "${EARLY_STOP_UNIFORM_DENSITY}" in
  1|true|yes|TRUE|YES)
    PIPELINE_ARGS+=(--early_stop_uniform_density)
    ;;
esac

case "${SKIP_LLM_JUDGE}" in
  1|true|yes|TRUE|YES)
    PIPELINE_ARGS+=(--skip_llm_judge)
    ;;
esac

python "run_pipeline.py" \
  "${PIPELINE_ARGS[@]}" \
  2>&1 | tee "${log_file}"

exit_code=${PIPESTATUS[0]}
if [[ ${exit_code} -ne 0 ]]; then
  echo "[WARN] alpha grid failed with exit_code=${exit_code}."
else
  echo "[OK] alpha grid finished successfully."
fi
echo

echo "[DONE] All alpha runs finished."
