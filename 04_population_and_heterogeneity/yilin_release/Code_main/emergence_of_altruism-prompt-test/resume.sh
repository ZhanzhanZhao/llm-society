#!/usr/bin/env bash
# Resume completed epochs in place. Visibility / BBS / prompt style are read from each run folder.
# Set RESUME to an Experiments_* root or a single run directory, then: bash resume.sh
set -euo pipefail
cd "$(dirname "$0")"

RESUME=Experiments_YYYYMMDD_HHMMSS_prompt_calc

python run_pipeline.py \
  --mode deception \
  --resume "$RESUME" \
  --models gemini-2.5-pro \
  --visibility own \
  --extra-steps 1 \
  --skip-llm-judge
