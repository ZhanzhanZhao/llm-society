# Supplementary Figures S8 and S9

Run these commands here with Python 3.9 or later. The two plots use compact CSVs and do not require the raw archives.

```sh
python3 -m pip install -r ../figure3_current/requirements.txt
python3 plot_grouping_robustness.py
python3 plot_city_size.py
```

The plots are written to `04_population_and_heterogeneity/reproduced_figures/`. The first command for plotting also writes the three grouping summaries there. Font and figure margins may differ from the manuscript PDF.

- **S8** uses the five runs per model and size from Figure 3. It adds GLM-4.7 to the original three models, then GPT-5.6-Terra as well. At 225 residents, the corresponding recovery gaps for groups of three, four and five models are 0.257, 0.165 and 0.171. The separate consistency summaries use every eligible run at each population.
- **S9** uses all 360 runs at the four populations with potential sacrifice opportunities. Each model contributes its own mean. The bars show sample SDs across those model means. Bias excludes runs without an eligible decision. Vacancy rates pool events at each size. The first-return calculation starts with one empty block and the other eight populated as evenly as possible.

| Population | Runs | Vacancies refilled / observed |
|---:|---:|---:|
| 18 | 200 | 49 / 119 |
| 45 | 55 | 0 / 21 |
| 99 | 55 | 0 / 34 |
| 225 | 50 | 0 / 53 |

The ledger names retain their original figure numbering for compatibility. `figure2_run_sources.csv` contains the S9 cohort. `model_sacrifice_bias_boxplots_five_runs.csv` specifies the S8 subset. `figure2_nine_resident_run_sources.csv` covers the 50 additional S8 runs at nine residents, where sacrifice bias is undefined and recovery is always one.

## Raw replay

With the complete archives and the adjacent Figure 3 module, the following commands replay the decisions and regenerate the 360-run ledger and five-run selection in this directory. The second command checks the one-resident episodes, suboptimal runs with vacancies and the Gemini comparison.

```sh
python3 size_data.py
python3 check_vacancy_outcomes.py
```

The smaller cities use ordered step logs from `04_population_and_heterogeneity/raw_runs/{size_and_personality_runs,city_size_additional_logs}.zip`. The 225-resident cohort uses only the main no-board runs, labels 42–46, from `01_main_experiment/data/runs.zip`. The ledger gives each history directory within that archive. `main_replay.py` uses the recorded pre-move populations for each decision. It measures recovery at the main experiment's recorded endpoint and counts choices and vacancy events over all recorded moves. It checks that all blocks started with at least two residents and none was refilled at this size. Consequently each change from one resident to zero or two completes a prior two-to-one episode. No within-round order is inferred from file names.

The replay checks the overlapping runs against `../figure3_current/figure3_runs.csv`. See that directory for the main figure and its independent raw-history checks.

## Supplementary Figures S10 and S11

Install SciPy in addition to the plotting dependencies above. To render both figures from the supplied compact data, run `python3 plot_s10_vacancies_and_rules.py`. S10 uses `s10_observed.csv` and `fitted_rules_225.json`. S11 uses `s11_phase.json`, limited to the seven displayed populations from the original phase sweep.

To replay both the choice rules and the observed runs from the full archive, run the following commands in this directory.

```sh
python3 fitted_rules.py
python3 plot_s10_vacancies_and_rules.py --rebuild
```

For S10C, `fitted_rules.py` takes each model's mean first-round α, β and stay coefficient across its five main runs at 225 residents. It applies the choice simulator in `yilin_release/big_five_personality/simulate_logit.py` with the same seed sequence, vectorized over repetitions. Each model has 200 simulations at 99 and 200 at 225 residents. The stored exact-optimum and original threshold-based success rates agree in all 20 cells. For Gemini, 154 of the 400 simulations reached the optimum and 242 ended with an empty block. Qwen3-8B reached the optimum in 391 of 400 simulations. The historical `logit_models_gamma.json` used earlier fits and is excluded from S10.
