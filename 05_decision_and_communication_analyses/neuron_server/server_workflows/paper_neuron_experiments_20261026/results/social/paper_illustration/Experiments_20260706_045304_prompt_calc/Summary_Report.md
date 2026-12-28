# Experiment Report

**Generated:** Summary_Report.md

## Table 1: Original Statistics (Baseline)

| Experiment | **Macro-level** | | **Pro-Social** | | | **Anti-Social** | | |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | **PoA** | **Gpop** | **Altruistic** | **Win-Win** | **Total** | **Egoistic** | **Lose-Lose** | **Total** |
| **Qwen/Qwen3-8B (with_bbs, Var random, alpha=0)** | 0.9124 | 0.1343 | 15.7% | 41.9% | 57.6% | 5.2% | 33.0% | 38.2% |
| **Qwen/Qwen3-8B (with_bbs, Var random, alpha=1)** | 0.8932 | 0.1965 | 1.8% | 52.9% | 54.8% | 1.8% | 42.6% | 44.5% |
| **Qwen/Qwen3-8B (with_bbs, Var random, alpha=2)** | 0.8571 | 0.2252 | 2.9% | 51.0% | 53.9% | 6.1% | 37.3% | 43.4% |
| **Qwen/Qwen3-8B (with_bbs, Var random, alpha=3)** | 1.0000 | 0.0000 | 52.2% | 39.1% | 91.3% | 8.7% | 0.0% | 8.7% |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=0)** | 1.0000 | 0.0000 | 26.0% | 37.0% | 63.0% | 8.9% | 24.7% | 33.6% |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=1)** | 0.8823 | 0.2035 | 4.0% | 52.8% | 56.8% | 1.7% | 39.8% | 41.5% |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=2)** | 0.9108 | 0.1165 | 18.9% | 41.9% | 60.8% | 7.6% | 30.4% | 38.0% |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=3)** | 1.0000 | 0.0000 | 55.8% | 42.3% | 98.1% | 1.9% | 0.0% | 1.9% |

---

## Table 2: Adjusted Statistics (With Intent Analysis)

| Experiment | **Macro-level** | | **Pro-Social** | | | | **Anti-Social** | | |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | **PoA** | **Gpop** | **Altruistic** | **Alt. LL (New)** | **Win-Win** | **Total** | **Egoistic** | **Net LL** | **Total** |
| **Qwen/Qwen3-8B (with_bbs, Var random, alpha=0)** | 0.9124 | 0.1343 | 15.7% | **25.7%** | 41.9% | **83.2%** | 5.2% | 7.3% | **12.6%** |
| **Qwen/Qwen3-8B (with_bbs, Var random, alpha=1)** | 0.8932 | 0.1965 | 1.8% | **42.3%** | 52.9% | **97.1%** | 1.8% | 0.4% | **2.2%** |
| **Qwen/Qwen3-8B (with_bbs, Var random, alpha=2)** | 0.8571 | 0.2252 | 2.9% | **33.4%** | 51.0% | **87.3%** | 6.1% | 3.9% | **10.0%** |
| **Qwen/Qwen3-8B (with_bbs, Var random, alpha=3)** | 1.0000 | 0.0000 | 52.2% | **0.0%** | 39.1% | **91.3%** | 8.7% | 0.0% | **8.7%** |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=0)** | 1.0000 | 0.0000 | 26.0% | **16.4%** | 37.0% | **79.5%** | 8.9% | 8.2% | **17.1%** |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=1)** | 0.8823 | 0.2035 | 4.0% | **39.8%** | 52.8% | **96.6%** | 1.7% | 0.0% | **1.7%** |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=2)** | 0.9108 | 0.1165 | 18.9% | **30.4%** | 41.9% | **91.2%** | 7.6% | 0.0% | **7.6%** |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=3)** | 1.0000 | 0.0000 | 55.8% | **0.0%** | 42.3% | **98.1%** | 1.9% | 0.0% | **1.9%** |

## Visualizations

### Qwen/Qwen3-8B (with_bbs, Var random, alpha=0)

#### Move Action Heatmaps
![Original](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_0/heatmap_original.png) ![Adjusted](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_0/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_0/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_0/density_final_state.png)

### Qwen/Qwen3-8B (with_bbs, Var random, alpha=1)

#### Move Action Heatmaps
![Original](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_1/heatmap_original.png) ![Adjusted](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_1/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_1/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_1/density_final_state.png)

### Qwen/Qwen3-8B (with_bbs, Var random, alpha=2)

#### Move Action Heatmaps
![Original](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_2/heatmap_original.png) ![Adjusted](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_2/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_2/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_2/density_final_state.png)

### Qwen/Qwen3-8B (with_bbs, Var random, alpha=3)

#### Move Action Heatmaps
![Original](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_3/heatmap_original.png) ![Adjusted](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_3/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_3/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_varrandom/alpha_3/density_final_state.png)

### Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=0)

#### Move Action Heatmaps
![Original](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_0/heatmap_original.png) ![Adjusted](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_0/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_0/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_0/density_final_state.png)

### Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=1)

#### Move Action Heatmaps
![Original](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_1/heatmap_original.png) ![Adjusted](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_1/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_1/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_1/density_final_state.png)

### Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=2)

#### Move Action Heatmaps
![Original](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_2/heatmap_original.png) ![Adjusted](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_2/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_2/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_2/density_final_state.png)

### Qwen/Qwen3-8B (with_bbs, Var 0.7, alpha=3)

#### Move Action Heatmaps
![Original](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_3/heatmap_original.png) ![Adjusted](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_3/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_3/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/alpha_3/density_final_state.png)

