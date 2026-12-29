# When cooperative LLM agents self-organize into inefficient societies

**Zhanzhan Zhao, Yilin Jiang, Haoyang Li, and Zihong Xu**

How can agents routinely cooperate and still form an inefficient society? In this variant of Schelling’s city model, each resident chooses whether to stay or move. Every move changes the opportunities available to later residents. The code and data connect individual decisions to the collective outcomes that emerge.

[Figure 3 data and code](04_population_and_heterogeneity/analysis/figure3_current/) · [Figure 4 data and code](04_population_and_heterogeneity/analysis/figure4_current/) · [Table S9 data and code](02_robustness/information_access/table_s9/) · [Citation](#citation)

## Reproduce Figures 3 and 4

The two compact run tables support offline analysis without API access. From the root of a local copy, run the following with Python 3.10 or later.

~~~sh
python3 -m pip install "numpy>=1.24" "matplotlib>=3.7,<3.11"
python3 04_population_and_heterogeneity/reproduce_figures.py 3 4
~~~

The runner writes the figures and source tables into `04_population_and_heterogeneity/reproduced_figures/`. Add `--data-only` to regenerate the CSV files using only the Python standard library.

| Comparison | Runs per cell | How observations were selected |
|---|---:|---|
| [Figure 3](04_population_and_heterogeneity/analysis/figure3_current/figure3_runs.csv) | 5 | 250 runs across ten models and five sizes. The 225-resident column uses main-experiment runs without a message board, seeds 42–46. At 18 residents, the common eligible seeds were 44, 45, 47, 51 and 52. At nine residents there were no sacrifice opportunities. |
| [Figure 4A](04_population_and_heterogeneity/analysis/figure4_current/figure4_runs.csv) | 3 | Seeds 42–44 throughout. The 0% baseline uses the main experiment without a board. The 100% column uses the corresponding strength in Table S20. The intermediate columns use the partial-assignment experiment. |
| [Figure 4B and C](04_population_and_heterogeneity/analysis/figure4_current/figure4_cells.csv) | 3 | The same seven model pairings with identities withheld or disclosed, at four Gemini shares. The complete Figure 4 contains 98 cells and 294 run records. |

Table S2A averages ten runs per model. Its full-sample means can therefore differ from the plotted subsets. The same 21 baseline observations contribute to both figures. Count them once when pooling observations.

## Research data

The [paper index](PAPER_INDEX.md) links the figures and supplementary tables to their inputs and analysis scripts. The repository includes code, compact results, [publication figures](00_paper/pics/) and human group summaries. Larger experiment records are distributed with the [data release](https://github.com/ZhanzhanZhao/llm-society/releases/tag/data-v1). You can reproduce the main plots from the compact tables without downloading the large files.

| Directory | Contents |
|---|---|
| [00 · Experimental setup](00_paper/) | Figure 1 source and selected manuscript figures |
| [01 · Main experiment](01_main_experiment/) | Simulator, 200-run manifest, recovery, fitted weight on others’ utility, choice biases and Figure 2 |
| [02 · Sensitivity analyses](02_robustness/) | Initial placement, prompts, information access and the definition of altruistic sacrifice |
| [03 · Reference groups](03_reference_populations/) | Human study interface, aggregate outcomes and analysis scripts, plus reinforcement-learning policies and evaluation |
| [04 · Population size and heterogeneity](04_population_and_heterogeneity/) | Figures 3 and 4, supplementary figures, personality descriptions, model mixtures and disclosure |
| [05 · Decisions and communication](05_decision_and_communication_analyses/) | Token sharing, isolated choices, reported explanations, message-board behavior and activation interventions |

From the repository root, install the analysis dependencies and request the records for the comparisons you want to check.

~~~sh
python3 -m pip install -r requirements.txt
python3 download_data.py --list
python3 download_data.py 01 04
python3 download_data.py 01 04 --verify
python3 01_main_experiment/code/replay.py main --all
python3 04_population_and_heterogeneity/reproduce_figures.py 3 4 --from-archive
~~~

Run `python3 download_data.py` with no section numbers to install the full standard set of 21 assets (approximately 594 MB to download). The script checks each SHA-256 digest in [DATASETS.json](DATASETS.json) and preserves the paths used by the analysis scripts. Existing files with different content are left in place. If you downloaded the assets manually, use `python3 download_data.py --from-dir /path/to/assets`. Run `python3 download_data.py --verify` to check an installation offline.

The two compressed Qwen3-8B feature datasets (10.52 GB combined) are optional for refitting. The [neuron guide](05_decision_and_communication_analyses/neuron_server/) explains how to reconstruct them. Checking the saved transfer scores, plotting the interventions and reproducing the main paper figures require neither the feature tensors nor access to a model server.

## Scope and verification

- The main-experiment replay checks 200 runs covering 175,950 decisions. The RL benchmark checks 110 evaluation trajectories across ten independently trained policies. Each experiment has its own sample and stopping rules.
- The human release contains [aggregate results and analysis code](03_reference_populations/human/). Individual decisions, messages, questionnaires, identifiers and participant screenshots are excluded. The public personality figures use aggregate boxplot statistics. Scripts that read individual human records require separate access to those records.
- Some supplementary conditions have only saved estimates or endpoints. The component guides identify where full decision histories are available. Historical source inventories describe the original inputs. Use the public release checksums when verifying a download.
- Offline analyses require no API access. For new model calls, use your own provider configuration. The main runner reads `MODEL_BASE_URL` and `MODEL_API_KEY` from the environment and defaults to a dry run. Historical scripts have placeholders where provider settings were removed. Keep credentials out of version control. New model calls can incur costs and may yield different responses.

## Citation

Use GitHub’s **Cite this repository** button or download the [BibTeX entry](CITATION.bib). Include the commit hash or release tag used for your analysis. [CITATION.cff](CITATION.cff) provides the machine-readable author and repository metadata.

**Manuscript**  
Zhanzhan Zhao, Yilin Jiang, Haoyang Li, and Zihong Xu. *When cooperative LLM agents self-organize into inefficient societies*. Preprint in preparation. An arXiv identifier will be added when available.
