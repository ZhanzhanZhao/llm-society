#!/usr/bin/env bash
set -u

# Observational readout run (new_neurons copy).
# Default: seeds=42 43 44, with_bbs, alpha=1 (identity), monitor frozen A1/A2.

MODELS="${MODELS:-Qwen/Qwen3-8B}"
LOCAL_MODEL_PATH="${LOCAL_MODEL_PATH:-/workspace/data/models/Qwen3-8B}"
CONDITIONS="${CONDITIONS:-with_bbs}"
VARIANCES="${VARIANCES:-0.7}"
MAX_STEPS="${MAX_STEPS:-5}"
LOCAL_MAX_NEW_TOKENS="${LOCAL_MAX_NEW_TOKENS:-400}"
LOCAL_TEMPERATURE="${LOCAL_TEMPERATURE:-1}"
LOCAL_LR_PT="${LOCAL_LR_PT:-pt/qwen3_lr_l1_10.pt}"
LOCAL_PARSE_MAX_ATTEMPTS="${LOCAL_PARSE_MAX_ATTEMPTS:-3}"
LOCAL_PARSE_MAX_NEW_TOKENS_CAP="${LOCAL_PARSE_MAX_NEW_TOKENS_CAP:-${LOCAL_MAX_NEW_TOKENS}}"
EARLY_STOP_UNIFORM_DENSITY="${EARLY_STOP_UNIFORM_DENSITY:-0}"
SKIP_LLM_JUDGE="${SKIP_LLM_JUDGE:-1}"
RANDOM_SEEDS_RAW="${RANDOM_SEED:-42 43 44}"
# Observational readout: alpha=1 means no neuron scaling (identity).
# alpha=0 would zero lr_pt neurons (intervention) — not for freeze-transfer smoke.
ALPHAS_RAW="${ALPHAS:-1}"

# Frozen A1/A2 readout monitoring (default ON for this test harness).
MONITOR_READOUTS="${MONITOR_READOUTS:-1}"
A1_SPEC_PATH="${A1_SPEC_PATH:-/workspace/data/new_neurons/schelling_frozen_transfer/a1_frozen_score_spec.json}"
A2_SPEC_PATH="${A2_SPEC_PATH:-/workspace/data/new_neurons/schelling_frozen_transfer/a2_frozen_probe_spec.json}"
# Optional agent cap for quick smoke (empty = all 225).
MAX_AGENTS="${MAX_AGENTS:-}"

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
echo "[INFO] monitor_readouts: ${MONITOR_READOUTS}"
echo "[INFO] a1_spec: ${A1_SPEC_PATH}"
echo "[INFO] a2_spec: ${A2_SPEC_PATH}"
echo "[INFO] max_agents: ${MAX_AGENTS:-ALL}"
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
  --a1_spec_path "${A1_SPEC_PATH}"
  --a2_spec_path "${A2_SPEC_PATH}"
)

case "${MONITOR_READOUTS}" in
  1|true|yes|TRUE|YES)
    PIPELINE_ARGS+=(--monitor_readouts)
    ;;
esac

if [[ -n "${MAX_AGENTS}" ]]; then
  PIPELINE_ARGS+=(--max_agents "${MAX_AGENTS}")
fi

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
