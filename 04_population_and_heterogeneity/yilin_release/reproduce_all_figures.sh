#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/big_five_personality"

echo "[1/5] Main Fig: GSD-1 cooperation (gsd1_cooperation.pdf)"
python3 scripts/fig_gsd1.py data_tables/gsd1_measures_table.tex

echo "[2/5] Main Fig & SI: Population size heatmaps (city_size_boxplots[_full].pdf)"
python3 scripts/fig_size_heat.py
python3 scripts/fig_size_heat.py --full

echo "[3/5] Main Fig: Agent profiles & heterogeneous populations (sa_fig_composition.pdf)"
python3 scripts/fig_composition.py

echo "[4/5] Supplementary Figs: Size mechanisms, grouping robustness, empty blocks, rule phase"
python3 scripts/fig_size_supp.py

echo "[5/5] Supplementary Figs: Profile strength & human Big Five (sa_fig_profiles.pdf)"
python3 build_sciadv_figures.py

echo "All figures regenerated cleanly."
