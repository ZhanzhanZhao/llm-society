# Figure 4 · Population heterogeneity and collective efficiency

Every cell in the figure represents **three runs (seeds 42, 43 and 44)** of a city with 225 residents, nine blocks, and no message board. The released data include 294 run endpoints for 98 cells. The plot uses the same seed subset throughout.

| Panel | Quantity varied | Source | Runs |
| --- | --- | --- | ---: |
| A, 0% | No added personality description | Main experiment, Table S2A | 21 |
| A, 20–80% | Share receiving the personality description | Partial-population experiment, Table S21 | 84 |
| A, 100% | All residents receive the description | Selected strength from Table S20 | 21 |
| B | Gemini-2.5-Pro share, model identities withheld | Table S23 | 84 |
| C | Gemini-2.5-Pro share, model identities disclosed | Table S23 | 84 |

Table S2A summarizes ten runs per model and Table S20 summarizes five. Their respective subsets of three runs can have different means from the full tables. The 0% values come directly from the main experiment. Panel A uses the same description strength in each row for the 20–100% conditions. The condition codes A55 and A6 indicate quite warm and very warm, respectively, and O6 indicates very curious for Qwen3-32B.

## Reproduce the figure

Run these commands from this folder with Python 3.9 or later. Matplotlib 3.8.3 and Arial reproduce the original typography. The script falls back to DejaVu Sans when Arial is unavailable.

```sh
python -m pip install matplotlib
python reproduce_figure4.py
```

The default command reads `figure4_runs.csv`, recomputes recovery from the nine final block populations, validates each treatment and seed, and writes both CSVs and the figure as PDF and PNG into `reproduced/`. Pass `--data-only` to use only the Python standard library. No model or API calls are required.

To rebuild the run-level file independently from the full archive, run the following from this same folder.

```sh
python reproduce_figure4.py --from-archive --out from_archive
```

The archive root is inferred from the folder layout. If stored elsewhere, supply `--root /path/to/archive`. This directory must contain the following files.

- `01_main_experiment/data/runs.zip` contains the main-experiment trajectories. At 0%, the script counts the destinations of all 225 residents at the recorded convergence step or, when unavailable, the last completed step.
- `04_population_and_heterogeneity/yilin_release/big_five_personality/results/paper_metrics_mini.json` and `paper_metrics_macbook.json` contain the other runs. Where both files contain the same treatment and seed, the latter takes precedence following the original aggregation code. This applies to the three GLM-4.7 runs at 100%, for which both files report the same optimal distribution.

## Reading the data

- `figure4_runs.csv` has one row per model, panel, share (percent), and seed. In panels B and C, `model` identifies Gemini's partner. The `source` field locates a run directory in the ZIP or a zero-based record index in the JSON file after the # sign. The endpoint round is one-based when recorded in the main archive. The other records provide final populations directly.
- `figure4_cells.csv` reports the mean and sample standard deviation of recovery and the number of runs reaching the optimum for each cell. A run reaches the optimum exactly when all nine blocks have 25 residents.

For block population *n*, each resident receives utility min(*n*/25, 1.5 − *n*/50). The script sums utility over all residents to obtain *U*. With *s* = 1/(1 + √(1/3)), recovery is *R* = (*U*/225 − *s*)/(1 − *s*). The plotted values use two decimal places. The upper number counts optimal runs out of three, and the black frame marks the smallest tested positive share at which all three runs were optimal.
