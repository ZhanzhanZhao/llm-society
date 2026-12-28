# Population size, personality and mixed-model societies

Figures 3 and 4 use the main experiment as a common reference. Start with [Figure 3](analysis/figure3_current/) or [Figure 4](analysis/figure4_current/). Run `python3 download_data.py 01 04` from the repository root before replaying the raw records. The public personality plots use group-level human statistics.

## Reproduce the results

Run these commands from this directory with Python 3.10 or later. Figure generation uses NumPy, pandas, SciPy and Matplotlib. The figures, raw-data checks and questionnaire scoring run offline.

```bash
python -m pip install "numpy>=1.24" "pandas>=2" "scipy>=1.10" "matplotlib>=3.7,<3.11"
python reproduce_figures.py
python reproduce_figures.py --data-only --from-archive
python analysis/population_size/size_data.py
python analysis/population_size/fitted_rules.py
python analysis/population_size/plot_s10_vacancies_and_rules.py --rebuild
python analysis/population_size/check_vacancy_outcomes.py
```

To reproduce a subset, for example Figures 3 and 4, run `python reproduce_figures.py 3 4`. The two main figures and Figures S8–S11 render from compact tables. Replaying the raw decisions requires the complete archives. Other selectors are `S8`, `S9`, `S10-S11`, `S12` and `S13`. Figure files go to `reproduced_figures/`.

The two commands below reconstruct the disclosed and withheld explanation analyses in sequence. They write intermediate decision records and summaries under `reproduced_data/gemini_identity/` and require about 190 MB of additional disk space.

```bash
python analysis/gemini_identity/audit_reasoning.py
python analysis/gemini_identity/compare_explanations.py
```

## Find an experiment

The directory abbreviated as `results/` in this table is `yilin_release/big_five_personality/results/`.

| December paper | Data and source code |
| --- | --- |
| Fig. 3 and Tables S15–S17. Efficiency, sacrifice bias and choice weights across population sizes | `analysis/figure3_current/figure3_runs.csv` links the 250 plotted runs to their source records. `figure3_panels_AB.csv` includes the five-run main-experiment estimates of α at 225 residents. For smaller sizes see the two `results/paper_metrics_*.json` files and the supplementary replay below. Earlier results in `size_runs_fig3.json` and `paper_tables.json` predate the replacement of the 225-resident cohort. |
| Figs. S8–S11 and Table S18. Alternative groups, empty blocks, first returns and fitted rules | [analysis/population_size](analysis/population_size/) provides the ledgers, replay and plotting scripts. `size_data.py` verifies the smaller cities against decision logs and uses `main_replay.py` at 225. `fitted_rules.py` applies the updated model parameters for S10C, replacing the earlier `logit_models_gamma.json`. The S11 phase sweep is unchanged. |
| Fig. 4 and Tables S21–S23. Personality in part of the population, model mixture and identity disclosure | `analysis/figure4_current/figure4_cells.csv` gives the 98 plotted cells. `figure4_runs.csv` links all 294 runs to source records. The `share` and `mix` keys in `results/paper_tables.json` also cover subgroup biases and supplementary mixtures. |
| Table S19, Table S20 and Fig. S12. Choosing personality descriptions and varying their strength | The 100 shared situations and individual model responses are in `yilin_release/big_five_personality/static_states.json` and `results/static_*.jsonl`. `analysis/screening_audit.json` describes the available actions in those situations. Dynamic estimates are under `persona` in `results/paper_tables.json`. The figure script and the aggregate statistics used to draw the human boxplots are in `analysis/personality/`. |
| Fig. S13. Repeated Big Five inventory | `yilin_release/questionnaire/` contains exact model prompts, balanced item orders, raw responses, scoring code, trait summaries and selected-profile changes. The compact two-panel plotting script is `analysis/personality/plot_questionnaire_summary.py`. It recreates the underlying panel analyses with a different layout from the archived PDF. |
| Table S24. Gemini's explanations in mixed societies | `raw_runs/gemini_identity_runs.zip` contains ordered choices, assignments and model responses. `analysis/gemini_identity/` contains the audit code, the reported examples, the paired comparison and the run summaries. The recorded explanations and literal phrase counts are descriptive. |

**Population size.** Section S10 covers 1,360 runs across four- and nine-block layouts. Figure 3 uses 250 of them, five per model at each of five nine-block populations (9, 18, 45, 99 and 225). The run labels are 42–46 except at 18 residents, where 44, 45, 47, 51 and 52 were the five lowest shared labels with a sacrifice opportunity for every model. At nine residents sacrifice bias is undefined. All observed 225-resident outcomes in Figures 3 and S8–S10 use five main runs per model without communication. Figure S9 uses 360 runs at 18, 45, 99 and 225 residents. The primary grouping follows the sign of mean sacrifice bias across ten main runs per model without communication.

**Heterogeneity.** All Figure 4 cells use three runs with labels 42–44. The 0% column of panel A uses the main experiment without communication and the 100% column uses the selected whole-population personality condition. The targeted dimension is agreeableness for six models and openness for Qwen3-32B. In Figure 4B/C each of seven partners is paired with Gemini at four mixture fractions, three runs per fraction, with identities withheld or disclosed. All 168 Gemini-mixture runs have complete raw records in the supplied identity archive. The full set of saved outcome records also covers the partial-personality conditions and two additional pairings with Luna. The source archives contain no complete resident-level assignment and trajectory series for those additional pairings or for the intermediate personality fractions. The released run metrics support the reported aggregate comparisons.

## Raw records and provenance

| Packaged file | Contents |
| --- | --- |
| `raw_runs/size_and_personality_runs.zip` | 690 source run directories with available records for population-size or reported whole-population personality conditions, plus seven metrics files required by the replay programs. Directory prefixes match the November 20 archive. |
| `raw_runs/city_size_additional_logs.zip` | Additional step logs and final states from the November 22 city-size delivery. That delivery described 1,310 runs. The 480 run pairs already included in the first ZIP were removed after matching member path, size and CRC. The original manifest is retained. Read the two archives together. |
| `raw_runs/gemini_identity_runs.zip` | 168 runs, with complete assignments, step records and per-resident histories. Simulation console logs were omitted. |
| `yilin_release/` | Research code, run plans, intermediate metrics, prompts, original figure scripts and historical plots from the primary submission, plus the earlier repeated-questionnaire materials. `big_five_personality/run_small.py`, `run_group.py` and `sim/` contain the simulation protocols. They require access to the model services for new runs. The saved-data workflow above requires no credentials. |
| `provenance/` | Source hashes, questionnaire and identity verification, the primary release's member-by-member disposition and the original November 20 coverage ledger. That older ledger describes the entire earlier source before later deliveries and uses a broader set of experimental conditions than this component. |

Historical inventories describe the source collections before privacy filtering. See the [human study](../03_reference_populations/human/) for public group summaries. Model questionnaire responses are available in the release. Scripts for the original human questionnaire analysis require separate access to the individual records.

## Checks on the archived results

- At 225 residents the three-model minus seven-model gap is 41.97 percentage points in sacrifice bias and 0.25690 in recovery. Across the 160 runs at 45, 99 and 225 residents, a block fell from two residents to one on 112 occasions. The remaining resident left in 108 cases, three blocks regained a resident and one still held a single resident at the end.
- At 99 and 225 residents, Gemini finished at the optimum in all ten LLM runs. Its fitted rule reached the optimum in 154 of 400 simulations and ended with an empty block in 242. The updated S10 simulation uses five main-experiment estimates per model to fit the choice rule, with 200 simulations at each size.
- All 98 Figure 4 means and optimum counts agree with independent aggregation of the 294 entries. The disclosure audit reconstructed 151,425 resident decisions, including 75,645 by Gemini, in 84 matched pairs of runs. Gemini's mean sacrifice bias was +23.69 percentage points with identities withheld and +39.17 with identities disclosed.
- The repeated-questionnaire audit verified 1,520 valid model inventories from 1,544 attempts in 38 conditions, 40 per condition. Only aggregate human statistics are public. The verification records describe the checks on item mapping and scoring.
- Regenerated figures can differ in font choice and spacing. Figure S13 uses the verified questionnaire scores and the 35 published trait changes.
