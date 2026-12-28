# Fig. S6B and C · Qwen3-8B activation scaling

The figure compares activation multipliers λ = 0, 1, 2 and 3 in the 225-resident city with a message board. Each multiplier has three runs. The PDF is the exact vector graphic used in the manuscript. The PNG is a preview.

## Reproduce the figure

Use Python 3 with NumPy and Matplotlib. The reference build used Python 3.12, NumPy 1.26.4 and Matplotlib 3.8.3. From this directory, choose either command.

    python3 reproduce.py
    python3 reproduce.py --from-csv

The first command reads the original resident histories in the [source archive](https://github.com/ZhanzhanZhao/llm-society/releases/download/data-v1/paper_neuron_experiments.tar.gz), replays the order of decisions and checks the block populations before every action. The second uses the included CSV and also works when this directory is copied on its own. Both write to a new or existing reproduced/ directory by default. Use --out to change the destination. Neither requires a model, server connection or feature tensors.

## What the files contain

| File | Contents |
| --- | --- |
| observed_trajectories.csv | 9,900 decisions and 12 initial states. Each row gives the seed, multiplier, decision number, total utility U, recovery R, population Gini and nine block counts. |
| run_endpoints.csv | Final state and stopping rule for each of the 12 runs. The tar_member column gives the directory inside the source archive. |
| first_round_and_endpoints_sem.csv | For each multiplier, the initial state, 225 first-round states and one endpoint summary, giving 908 rows. |
| endpoints_mean_sem.csv | Mean, standard error of the mean (SEM), number of runs and number reaching the optimum for each multiplier. |
| intervention_three_seeds_SEM.pdf and first_round_and_endpoints_sem.png | Fig. S6B and C together, with the four mean curves, bands and endpoint estimates. |

## Run selection and measurement

All runs began with the same resident assignments and block counts (26, 18, 28, 39, 16, 16, 39, 30, 13). The source directories call the multiplier alpha. In the paper λ denotes activation scaling and α denotes the fitted preference weight. The seed identifies the turn order, verified by shuffling the residents with the seed plus the zero-based round number. It does not establish the random seed used for text generation.

| Seed | Source series under results/social/ | Early stopping |
| --- | --- | --- |
| 512 | paper_illustration/Experiments_20260706_045304_prompt_calc | All blocks half full |
| 42 | archived_qwen3_series | All blocks half full |
| 43 | latest_multiseed/Experiments_20260725_031512_prompt_calc | At least 90% stay in each of three consecutive rounds |

All runs had a five-round limit. We used the three explicitly identified seeds with complete records at all four multipliers under with_bbs_var0.7. The July 24 series lacks a seed label and matches the turn order of seed 42. Seed 44 lacks complete records for λ = 2 and 3. The plotted series exclude both.

Each plotted mean weights the three runs equally. Bands and error bars show one sample SD divided by √3 on either side of the mean. They describe variation in the estimated mean across these runs. The differing stopping rules matter when comparing final states. The first round is the interval observed in every run. Each endpoint is the last recorded state of its run, without extending trajectories.

For block counts n, U is the sum of n times the individual utility over all blocks. The recovery ratio is (U − U_self)/(225 − U_self), with U_self = 225/(1 + √(1/3)). Population Gini is the sum of absolute count differences over all ordered block pairs, divided by 2 × 9 × 225.

Panel A uses a separate run from the main experiment. [Table S14](../table_s14_three_seeds/) reports the same 12 runs as panels B and C. It distinguishes entering and staying in the block highlighted by the first public post. The earlier [seed 512 diagnostics](../message_following_diagnostics/summary_by_alpha.csv) are retained for comparison.
