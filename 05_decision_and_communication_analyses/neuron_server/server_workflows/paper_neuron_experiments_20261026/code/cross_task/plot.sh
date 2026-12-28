#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash plot.sh <C> <lasso_alpha>
#   OUT_PNG=figures/my_panel.png bash plot.sh 10 1e-5
#   CSV=nature/custom.csv OUT_PNG=1e-5_sandbox_D_metrics_panel.png bash plot.sh 10 1e-5


python plot_sandbox_social.py \
  --csv $1 \
  --only-panel \
  --out $2
