# Find the code and data behind a result

Numbering follows the December manuscript. See the [data guide](README.md#research-data) to retrieve the larger simulation records for offline replay. The human study is represented by group statistics and code.

## Main figures

| Figure | Where to start |
|---|---|
| 1 · City, example actions and endpoints | [Figure 1 drawing code and numerical provenance](00_paper/experimental_overview/). The population-size data contain the example Claude endpoint. |
| 2 · Opportunity-conditioned choice bias, fitted α and recovery | [Main experiment and analysis](01_main_experiment/), [human benchmark](03_reference_populations/human/) and [Double DQN benchmark](03_reference_populations/reinforcement_learning/). |
| 3 · Differences by population size | [Figure 3 runs, plots and replication checks](04_population_and_heterogeneity/analysis/figure3_current/) and [figure runner](04_population_and_heterogeneity/reproduce_figures.py). |
| 4 · Personality descriptions, model mixtures and disclosure | [Figure 4 runs and plotted cells](04_population_and_heterogeneity/analysis/figure4_current/) and the same figure runner. |

## Supplementary sections, figures and tables

| Section | Figures and tables | Code and supporting observations |
|---|---|---|
| S1 · Experimental setting and measurement | Initialization, sequential Double DQN, neural features and scaling | [Simulator](01_main_experiment/simulator/), [RL protocol, evaluations and policies](03_reference_populations/reinforcement_learning/), [neuron discovery code, selected-neuron checkpoint and feature data](05_decision_and_communication_analyses/neuron_server/). |
| S2 · Human experiment | Fig. S1, game screens and initial maps · Fig. S2, moves into sparser blocks · Table S1, measured Big Five scores | [Human interface, group summaries and analysis](03_reference_populations/human/). Fig. S1C is drawn in the manuscript's LaTeX source. |
| S3 · Main experiment | Table S2, ten models with and without a board, plus human and RL references | [Run manifest, trajectories and responses](01_main_experiment/data/), [estimators](01_main_experiment/code/) and [saved results](01_main_experiment/results/). |
| S4 · Definition of altruistic sacrifice | Table S3, expanded classification | [Reanalysis script](01_main_experiment/code/gsd1_lose_lose_sensitivity.py), [sensitivity results](02_robustness/lose_lose_sensitivity.txt) and [main run manifest](01_main_experiment/data/). |
| S5 · Initial placement | Fig. S3 and Tables S4–S5, random and high-variance starting cities | [Initialization records, estimates and plotting code](02_robustness/initial_placement/). |
| S6 · Strategic guidance | Tables S6–S8, guidance levels and recovery gaps | [Guidance data and code](02_robustness/strategic_guidance/) and [Table S8 estimates](02_robustness/strategic_guidance/comparison.csv). |
| S6.3 · Information access and wording | Table S9, both panels and the four-model check | [Reproduce Table S9](02_robustness/information_access/table_s9/) and [compare Qwen3-8B opportunities and block 8 decisions](02_robustness/information_access/table_s9/qwen_full_no_board.csv). |
| S7 · Isolated and dynamic choices | Fig. S4 and Table S10, token allocation · Tables S11–S12 and Fig. S5, isolated and matched choices · Table S13, five-decision branches | [Token decisions](05_decision_and_communication_analyses/token_sharing/), [isolated-city catalogue and matching](05_decision_and_communication_analyses/isolated_city/), [interaction history](05_decision_and_communication_analyses/interaction_audits/) and [counterfactual branches](05_decision_and_communication_analyses/downstream_branches/). |
| S8 · Residents’ explanations and public messages | Quoted decisions, coding instructions, reasoning and message patterns | [Explanation data and coding materials](05_decision_and_communication_analyses/resident_explanations/) and [main-experiment response archive](01_main_experiment/data/). |
| S9 · Public advice and neuron interventions | Fig. S6 and Table S14, interventions and response to advice · Fig. S7, cross-task transfer | [Fig. S6B and C, three seeds and plotting code](05_decision_and_communication_analyses/activation_behavior/fig_s6_three_seeds/), [Table S14, block choices by seed and multiplier](05_decision_and_communication_analyses/activation_behavior/table_s14_three_seeds/), [interaction audits](05_decision_and_communication_analyses/interaction_audits/) and [transfer scores, figure verification and upstream code](05_decision_and_communication_analyses/neuron_server/). |
| S10 · Size and vacancies | Tables S15–S18 and Figs. S8–S11, including group definitions, return moves, persistent vacancies and fitted rules | [Population-size analyses](04_population_and_heterogeneity/analysis/population_size/) and [size, personality and disclosure run archives](04_population_and_heterogeneity/raw_runs/). |
| S11 · Population heterogeneity | Tables S19–S21 and Figs. S12–S13, personality and allocation · Tables S22–S24, mixtures, disclosure and reasoning | [Personality](04_population_and_heterogeneity/analysis/personality/), [composition](04_population_and_heterogeneity/analysis/figure4_current/), [identity-disclosure audit](04_population_and_heterogeneity/analysis/gemini_identity/) and [questionnaire sources](04_population_and_heterogeneity/yilin_release/questionnaire/). |
