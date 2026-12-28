# Figure 3 — population size, altruistic sacrifice and recovery

Run from this directory with Python 3.9 or later. The CSV-only workflow uses the standard library.

```sh
python3 -m pip install -r requirements.txt
python3 reproduce.py
```

The default command reads the compact run table and writes the PDF, PNG and four CSVs to `reproduced/`. The manuscript filename `city_size_boxplots.pdf` is retained. Rendering can vary slightly with the installed fonts and Matplotlib version. To rebuild the data in the full archive, run either command below. Omit `--data-only` to render the figure too.

```sh
python3 reproduce.py --rebuild --data-only
python3 reproduce.py --verify-raw --data-only
```

- `--rebuild` selects the original measurements and checks them against the bundled `figure3_runs.csv`. At 225 residents it uses **only the main experiment**, GSD 1, no message board, run labels 42–46 from `01_main_experiment/results/excess_choice_results.json`. The figure uses five runs per model, while Table S2 reports ten. The earlier size sweep's separate 225-resident runs are excluded.
- For 9, 18, 45 and 99 residents, the sources are `04_population_and_heterogeneity/yilin_release/big_five_personality/results/paper_metrics_{macbook,mini}.json`. The run labels are 42–46 except at 18 residents, where the first five shared labels with a sacrifice opportunity for every model are 44, 45, 47, 51 and 52. The labels identify archived runs and do not establish that randomization was independently verified across models.
- `--verify-raw` also checks 250 runs (76,644 decisions) from `01_main_experiment/data/runs.zip` and `04_population_and_heterogeneity/raw_runs/{size_and_personality_runs,city_size_additional_logs}.zip`. It verifies final populations, recovery, eligible decisions and bias using recorded choices. For the main experiment it checks the original trajectory and state digests. Paths are relative to the archive root, which can also be passed as `--root PATH`.

## Data

- `figure3_runs.csv` contains relative sources and identifiers, final block populations, recovery, sacrifice bias in percentage points and the number of eligible decisions. The additional main-experiment α column comes directly from the fitted results for 225 residents. It is not plotted or refitted here.
- `figure3_panels_AB.csv` gives equal-run means, sample SDs and counts reaching the optimum. At nine residents, sacrifice bias is undefined because the game offered no such moves. Missing values are blank.
- `figure3_panels_CD_by_seed.csv` gives model means and group differences within run labels. Groups are fixed by the sign of the mean sacrifice bias across all ten main runs without communication per model. The positive group consists of DeepSeek-Reasoner, Gemini-2.5-Pro and Qwen3-8B. Subtract the mean for the seven other models from the mean for these three, weighting models equally.
- `figure3_panels_CD_means.csv` averages the five differences at each size. At 225 residents the mean differences are 41.97 percentage points and 0.25690 recovery units.
