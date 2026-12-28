# Experiment Report

**Generated:** Summary_Report.md

## Table 1: Original Statistics (Baseline)

| Experiment | **Macro-level** | | **Pro-Social** | | | **Anti-Social** | | |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | **PoA** | **Gpop** | **Altruistic** | **Win-Win** | **Total** | **Egoistic** | **Lose-Lose** | **Total** |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, seed=42, alpha=1)** | 1.0000 | 0.0000 | 49.1% | 45.6% | 94.7% | 3.5% | 1.8% | 5.3% |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, seed=43, alpha=1)** | 0.9150 | 0.1699 | 3.3% | 52.8% | 56.0% | 2.6% | 40.2% | 42.8% |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, seed=44, alpha=1)** | 0.8823 | 0.2035 | 7.0% | 49.3% | 56.4% | 6.2% | 36.1% | 42.3% |

---

## Table 2: Adjusted Statistics (With Intent Analysis)

| Experiment | **Macro-level** | | **Pro-Social** | | | | **Anti-Social** | | |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | **PoA** | **Gpop** | **Altruistic** | **Alt. LL (New)** | **Win-Win** | **Total** | **Egoistic** | **Net LL** | **Total** |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, seed=42, alpha=1)** | 1.0000 | 0.0000 | 49.1% | **0.0%** | 45.6% | **94.7%** | 3.5% | 1.8% | **5.3%** |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, seed=43, alpha=1)** | 0.9150 | 0.1699 | 3.3% | **0.0%** | 52.8% | **56.0%** | 2.6% | 40.2% | **42.8%** |
| **Qwen/Qwen3-8B (with_bbs, Var 0.7, seed=44, alpha=1)** | 0.8823 | 0.2035 | 7.0% | **0.0%** | 49.3% | **56.4%** | 6.2% | 36.1% | **42.3%** |

## Visualizations

### Qwen/Qwen3-8B (with_bbs, Var 0.7, seed=42, alpha=1)

#### Move Action Heatmaps
![Original](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_42/alpha_1/heatmap_original.png) ![Adjusted](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_42/alpha_1/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_42/alpha_1/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_42/alpha_1/density_final_state.png)

### Qwen/Qwen3-8B (with_bbs, Var 0.7, seed=43, alpha=1)

#### Move Action Heatmaps
![Original](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_43/alpha_1/heatmap_original.png) ![Adjusted](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_43/alpha_1/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_43/alpha_1/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_43/alpha_1/density_final_state.png)

### Qwen/Qwen3-8B (with_bbs, Var 0.7, seed=44, alpha=1)

#### Move Action Heatmaps
![Original](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_44/alpha_1/heatmap_original.png) ![Adjusted](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_44/alpha_1/heatmap_adjusted.png)

#### Density Evolution
![Evolution](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_44/alpha_1/density_evolution_grid.png)

#### Final Density State
![Final](Experiments_20260730_001957_prompt_calc/Qwen/Qwen3-8B/with_bbs_var0.7/seed_44/alpha_1/density_final_state.png)

