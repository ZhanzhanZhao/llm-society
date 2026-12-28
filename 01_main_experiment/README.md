# Main experiment and measures

This component covers the ten-model experiment with and without a public message board, the behavioral measures in Supplementary Section S3 and the data behind Fig. 2. At each board setting, each model supplied all 225 residents in ten runs on the nine-block city. Run labels 42–51 identify the archived records. Original seed and temperature metadata were incomplete for some historical runs, so comparisons between conditions use condition means.

| Location | Contents |
|---|---|
| `data/runs.zip` | 200 run endpoints, 45,000 resident trajectories, recorded actions and explanations, available action counts, and the message board from all 100 board-enabled runs. |
| `data/run_manifest.csv` | Original location, combined digest of state and resident trajectories, decision count, and available ancillary files for each run. |
| `data/model_responses.zip` | Model requests and decoded responses from the 96 supplemental runs with API records (88,262 attempts). The release retains prompts, choices, usage and status where available. HTTP transport metadata is excluded. The other 104 runs have individual trajectories and decisions. |
| `results/excess_choice_results.json` | Run-level and grouped recovery, choice opportunities, conditional choice rates, uniform menu baselines, biases and first-round fits. `alpha_results.json` has the detailed fit records. |
| `results/reference_baselines.json` | The human and RL group estimates plotted in Figure 2. The public human results are aggregate only. |
| `results/figure2` | Full-precision plotting data, dot statistics and board/no-board contrasts from `analysis/figure1_revision`. The historical filenames are retained. |
| `results/alpha_upper_bound_sensitivity*` | Upper-bound sensitivity fits, likelihood profiles and pooled summary. |
| `simulator` | GSD 1 simulation source, settings, initialization and historical run index supplied in Zihong’s `GSD0_GSD1.zip`. |
| `code` | Shared estimators, figure and table renderers and a trajectory-level replay entry point. |

## Reproduce the measurements

Run these commands from the **archive root**, the directory containing this component. The first two require only Python 3.9+. For fitting and plotting, use Python 3.10+ with the packages in `01_main_experiment/requirements.txt`.

```sh
python 01_main_experiment/code/replay.py main
python 01_main_experiment/code/replay.py main --all
python 01_main_experiment/code/replay.py main --index 0 --fit
mkdir -p outputs
python 01_main_experiment/code/plot_main_figure.py --output outputs/fig2.pdf
```

Replay checks the SHA-256 digest, recorded and eligible decisions, endpoint populations, recovery, and all four category biases against the saved values for each run. Across the 200 runs there are 175,950 decisions, of which 175,628 enter the strict choice-bias analysis. A fit reconstructs each resident’s first-round menu, including staying. The coefficient on others’ combined utility is estimated alongside response sensitivity and the intercept for staying. Aggregate values give each run equal weight. The manuscript uses numerical units of percentage points for choice bias. In `excess_choice_results.json`, `excess_rate` is a proportion.

`plot_main_figure.py` regenerates the December three-panel arrangement and its means and SDs from the run records. The original typeset artwork is `00_paper/pics/gsd1_cooperation_v2.pdf`. `plot_gsd1_figures.py --figure 2 --out outputs` regenerates the earlier, taller artwork underlying the same comparison. The paper’s production files preserve final typography.

To reproduce sensitivity to the upper bound on the fitted coefficient, extract `data/runs.zip` to a scratch directory and run:

```sh
unzip -q 01_main_experiment/data/runs.zip -d outputs/main-replay
python 01_main_experiment/code/alpha_upper_bound_sensitivity.py --native-folders \
  --project-root outputs/main-replay --output-dir outputs/alpha-sensitivity
```

For the sensitivity to the definition of altruistic sacrifice, use the same extracted files and the command in `02_robustness/README.md`.

To inspect the live simulation plan without an API call:

```sh
python 01_main_experiment/simulator/run_new_experiment.py --model qwen3-8b --seed 42 --condition no_bbs
```

New live runs require the separate simulator requirements, a model endpoint and credentials supplied through the environment. The frozen runner describes the five-round supplemental protocol. The archived records supply the original historical stopping points, including runs produced with earlier implementations.
