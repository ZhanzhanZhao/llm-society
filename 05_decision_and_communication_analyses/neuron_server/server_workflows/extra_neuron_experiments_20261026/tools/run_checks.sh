#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONDONTWRITEBYTECODE=1
cd "$ROOT/new_neurons"
"$PYTHON_BIN" scripts/self_check.py
"$PYTHON_BIN" -m unittest discover -s tests -v
