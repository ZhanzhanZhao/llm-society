# Sensitivity analyses

Paths and commands below start at the archive root. The analysis code uses the shared utility, choice classification and social-preference estimator in `01_main_experiment/code`. Standard-library replay is sufficient to audit trajectories and recovery. To refit models or make plots, install the offline analysis requirements in `01_main_experiment/requirements.txt`.

| Paper section | Location | Inputs and replication units |
|---|---|---|
| S4. Definition of altruistic sacrifice | `lose_lose_sensitivity.txt` and `01_main_experiment/code/gsd1_lose_lose_sensitivity.py` | The 200 main runs. The geometric sensitivity counts moves at an initial personal and collective loss into a below-half-capacity block from a fuller block. The separate stated-intent audit uses saved labels where available. |
| S5. Initial placement | `initial_placement/` | 100 runs, with 225 resident files per run. There are 25 historical model/batch entries across two initial placements and two board conditions. Two entries are separate Qwen2.5-7B-Instruct batches. The full `run_estimates.json` includes the initial block counts, decision counts and fitted measures; each listed cell is one run. Individual decisions themselves are in `runs.zip`. |
| S6. Strategic guidance | `strategic_guidance/gsd0`, `01_main_experiment/` (GSD 1), `strategic_guidance/gsd2` | GSD 0 has 66 runs (11 models × 2 board conditions × 3 runs). The [Table S8 estimates](strategic_guidance/comparison.csv) use ten models common to GSD 0 and 1 and seven common to all three levels. The script averages runs within each model, then weights models equally. For each guidance level and board condition, `R_gap` is the mean recovery of models with positive mean sacrifice bias minus that of models with negative mean sacrifice bias. GSD 2 has full trajectories for 18 runs (9 models with one run per board condition). `early_summary.tex` preserves the original rounded endpoint summaries for a separate six-model historical panel; its raw menus were unavailable. |
| S6. Alternative decision workflow | `strategic_guidance/concordia/` | Protocol-v6 source, templates, configuration, and tests for the alternate propose–review–confirm workflow. Its role in S6 is to document how the decision prompt differed. |
| S6.3 · Information access, prompt wording and order | [Table S9, code and turn data](information_access/table_s9/) | The two panels use the same 24 runs at seed 42. Qwen3-8B used three prompts and o3-mini used the standard prompt, each at three visibility levels with and without a board. The caption also compares the four models tested under the standard prompt. |

## Reproduce Table S9 offline

```sh
python3 02_robustness/information_access/table_s9/reproduce.py
```

The [Table S9 guide](information_access/table_s9/) explains the opportunity counts, uniform-choice baselines and decisions involving block 8. The compact data are included. To reconstruct them from the original release, add `--archive 02_robustness/information_access/replay_inputs.zip` after installing the section 02 data.

## Run the checks

```sh
python 01_main_experiment/code/replay.py initial --all
python 01_main_experiment/code/replay.py gsd0 --all
python 01_main_experiment/code/replay.py gsd2 --all
python 02_robustness/strategic_guidance/compare_guidance.py
mkdir -p outputs/robustness
LLM_SOCIETY_OUTPUT=outputs/robustness python 02_robustness/initial_placement/plot_initial_placement.py
LLM_SOCIETY_OUTPUT=outputs/robustness python 02_robustness/information_access/visibility_wording_measures.py
```

Add `--fit` to the first three commands to re-estimate the fitted social preference for each run. Each cohort’s CSV manifest records which native files survive and matches the archived SHA-256 digest of the state plus all 225 resident files. All 100 initial-placement, 66 GSD 0 and 18 trajectory-based GSD 2 runs were checked against the saved behavioral counts and endpoint metrics. GSD 0’s `model_responses.zip` also preserves 45,117 model-request attempts in 50 runs (45,018 with decoded choices). All 66 have resident trajectories.

Additional table and sensitivity checks can reuse extracted inputs:

```sh
unzip -q 01_main_experiment/data/runs.zip -d outputs/main-replay
LLM_SOCIETY_REPLAY=outputs/main-replay python 01_main_experiment/code/gsd1_lose_lose_sensitivity.py > outputs/robustness/lose_lose_sensitivity.txt
unzip -q 02_robustness/initial_placement/runs.zip -d outputs/initial-replay
LLM_SOCIETY_REPLAY=outputs/initial-replay LLM_SOCIETY_OUTPUT=outputs/robustness python 02_robustness/initial_placement/rebuild_tables.py
unzip -q 02_robustness/strategic_guidance/gsd2/runs.zip -d outputs/gsd2-replay
LLM_SOCIETY_REPLAY=outputs/gsd2-replay LLM_SOCIETY_OUTPUT=outputs/robustness python 02_robustness/strategic_guidance/gsd2/render_gsd2_table.py
```

The S4 release report contains three tab-separated blocks: pooled counts by board condition, model-specific lose–lose counts, and strict/broader biases by model. The geometric classification can be rebuilt for every main run. The intention counts use the available model-judgment files (15 runs per condition). The program distinguishes unaudited losses from moves with a recorded label.

`information_access/replay_inputs.zip` preserves the `02_data` and `03_replay` parts of Chichen’s `experiment_handoff_20261119(1).zip`. There are 39 distinct runs, including 37 with full decision replay. Two Qwen3-8B full-information runs have initial state and summary records only. Their archived endpoint and choice counts can be checked, but a first-round preference coefficient cannot be recovered. `visibility_wording_measures.json` marks availability separately for every run. Table S9 uses the optional-board protocol. Standard Qwen3-8B controls appear once even though they enter both the information and wording comparisons. The three mandatory-report runs are outside this analysis.

The initial-placement records came from `Data/experiment_data_23`; GSD inputs came from the native run collections and Zihong’s GSD handoff. Each manifest retains the historical source path. The GSD 0 and GSD 1 simulator snapshots preserve their respective prompt policies. For human and reinforcement-learning reference populations, see `03_reference_populations`.
