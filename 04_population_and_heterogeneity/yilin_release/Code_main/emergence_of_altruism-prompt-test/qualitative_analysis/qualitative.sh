#!/usr/bin/env bash
# Appendix E grounded-theory qualitative coding (paper-scale defaults).
# Raw per-condition outputs stay under each experiment dir's qualitative_analysis/.
# Aggregate summaries land in qualitative_analysis/summaries/.
#
# Requires scripts/run_qualitative_analysis.py. Replace the --runs paths with
# your experiment directories.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python scripts/run_qualitative_analysis.py \
  --runs gemini-2.5-pro=PATH/gemini-2.5-pro \
         o3-mini=PATH/o3-mini \
         qwen3-8b=PATH/qwen3-8b \
         glm-4.7=PATH/glm-4.7 \
  --conditions no_bbs_var0.7 with_bbs_var0.7 \
  --sample-pct 20 --batch-size 20 --seed 42 \
  --summary-out "$ROOT/qualitative_analysis/summaries/qualitative_analysis_summary.md"
