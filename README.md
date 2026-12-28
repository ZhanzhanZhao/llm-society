# When cooperative LLM agents self-organize into inefficient societies

**Zhanzhan Zhao, Yilin Jiang, Haoyang Li, and Zihong Xu**

How can agents routinely cooperate and still form an inefficient society? In this variant of Schelling’s city model, each resident chooses whether to stay or move. Every move changes the opportunities available to later residents. The code and data connect individual decisions to the collective outcomes that emerge.

[Figure 3 data and code](04_population_and_heterogeneity/analysis/figure3_current/) · [Figure 4 data and code](04_population_and_heterogeneity/analysis/figure4_current/) · [Citation](#citation)

## Reproduce Figures 3 and 4

The two compact run tables support offline analysis without API access. From the root of a local copy, run the following with Python 3.10 or later.

~~~sh
python3 -m pip install numpy matplotlib
python3 04_population_and_heterogeneity/reproduce_figures.py 3 4
~~~

The runner writes the figures and source tables into `04_population_and_heterogeneity/reproduced_figures/`. Add `--data-only` to regenerate the CSV files using only the Python standard library.

| Comparison | Runs per cell | How observations were selected |
|---|---:|---|
| [Figure 3](04_population_and_heterogeneity/analysis/figure3_current/figure3_runs.csv) | 5 | 250 runs across ten models and five sizes. The 225-resident column uses main-experiment runs without a message board, seeds 42–46. At 18 residents, the common eligible seeds were 44, 45, 47, 51 and 52. At nine residents there were no sacrifice opportunities. |
| [Figure 4A](04_population_and_heterogeneity/analysis/figure4_current/figure4_runs.csv) | 3 | Seeds 42–44 throughout. The 0% baseline uses the main experiment without a board. The 100% column uses the corresponding strength in Table S20. The intermediate columns use the partial-assignment experiment. |
| [Figure 4B and C](04_population_and_heterogeneity/analysis/figure4_current/figure4_cells.csv) | 3 | The same seven model pairings with identities withheld or disclosed, at four Gemini shares. The complete Figure 4 contains 98 cells and 294 run records. |

Table S2A averages ten runs per model. Its full-sample means can therefore differ from the plotted subsets. The same 21 baseline observations contribute to both figures. Count them once when pooling observations.

## Citation

Use GitHub’s **Cite this repository** button or download the [BibTeX entry](CITATION.bib). Include the commit hash or release tag used for your analysis. [CITATION.cff](CITATION.cff) provides the machine-readable author and repository metadata.

**Manuscript**  
Zhanzhan Zhao, Yilin Jiang, Haoyang Li, and Zihong Xu. *When cooperative LLM agents self-organize into inefficient societies*. Preprint in preparation. An arXiv identifier will be added when available.
