#!/usr/bin/env bash
set -euo pipefail
BUNDLE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"
RUN_DIR="${RUN_DIR:-$BUNDLE_ROOT/runs/transfer_plot_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$BUNDLE_ROOT/runs"
mkdir "$RUN_DIR"
"$PYTHON_BIN" "$BUNDLE_ROOT/code/cross_task/plot_sandbox_social.py" \
  --csv "$BUNDLE_ROOT/results/transfer/results.csv" \
  --only-panel --outdir "$RUN_DIR" --out "$RUN_DIR/transfer.png"
echo "Figure: $RUN_DIR/transfer.png"
