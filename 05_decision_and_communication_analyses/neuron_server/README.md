# Qwen3-8B neuron discovery, transfer and intervention

The [browsable working directories](server_workflows/) contain the main code and the separate exploratory code. The [external-dependency inventory](server_workflows/external_dependencies.csv) records which large inputs are available locally or elsewhere.

Run `python3 download_data.py 05` from the repository root to install the archived workflow in [upstream_release](upstream_release/). It supplies the code, selected-neuron checkpoint, source decisions, features for both tasks, predictions, intervention trajectories and results used in Supplementary Sections S1.3 and S9. The two optional feature files are distributed separately in parts. The release excludes the pretrained Qwen3-8B model weights.

| Manuscript result | Where to find it |
|---|---|
| S1.3, identifying neurons associated with altruistic sacrifice | Inside `paper_neuron_experiments.tar.gz`, `code/neurons/` contains collection, CETT extraction, preprocessing and classifier code. Source decisions and prompts are in `data/source_discovery/`. The fitted classifier is `checkpoints/qwen3_lr_l1_10.pt`. The city features are in `dataset_qwen3.pt.zst`. |
| Fig. S7, transfer to token sharing | `results/transfer/results.csv` contains the selected set and 1,000 random subsets evaluated on the five reported metrics. The release includes held-out predictions, Lasso code, and the figure source. The token feature dataset is `token_dataset_social_stream_200_qwen3.pt.zst`. |
| Fig. S6B–C and Table S14, steering and responses to public advice | The original hook that scales the selected FFN activations is in `code/neurons/emergence_of_altruism/local_qwen_alpha_llm.py`. The [three-seed analysis](../activation_behavior/fig_s6_three_seeds/) combines four complete conditions each from `paper_illustration/` (512), `archived_qwen3_series/` (42) and `latest_multiseed/` (43). [Table S14](../activation_behavior/table_s14_three_seeds/) also lists all 12 runs. Seed 42 at λ = 3 had no post. Fig. S6A uses a separate seed-42 trajectory from the main experiment. |

The [earlier 28-run sweep](intervention_outcomes_provenance.md) includes 6,300 resident histories from seven multipliers. Further iterations in the author’s release have their own run counts and completion status. See the enclosed `EXPERIMENT_DATA_INDEX.md` for the distinctions between those series and the three plotted series.

## Verify the transfer result without unpacking any tensors

From this directory, run `python3 verify_transfer.py` to check the classifier, the complete 1,001-row comparison and the submitted PDF. Use `python3 verify_transfer.py --check-points` to compare all 5,005 plotted values with the score file. The [verification summary](transfer_verification.md) reports the selected set and best random subset on each metric. The original plotting script was also successfully run on the saved CSV during archive assembly.

## Read the results or reproduce the figure

From this directory, extract the small code-and-results tarball into a working directory. Viewing the results and rebuilding the plot need only this tarball:

```sh
mkdir -p work
tar -xzf upstream_release/paper_neuron_experiments.tar.gz -C work
cd work/paper_neuron_experiments
PYTHON_BIN="$(command -v python3)" bash tools/plot_transfer.sh
```

The plotting code imports NumPy, pandas, Matplotlib and seaborn. It creates a new figure directory under `runs/`. The original PDF is provided both inside the tarball and in the [December manuscript](../../00_paper/pics/transfer.pdf).

## Optional feature datasets

From the **repository root**, run `python3 download_data.py 05` to obtain the code archive, transfer scores, checkpoint and saved intervention data. To refit from the original features, download all files ending in `.part001` through `.part003` for the city dataset and `.part001` through `.part008` for the token dataset from the [data release](https://github.com/ZhanzhanZhao/llm-society/releases/tag/data-v1). Put the parts together in a folder called `parts` and run the following from the repository root.

~~~sh
dest=05_decision_and_communication_analyses/neuron_server/upstream_release
python3 tensor_parts.py join dataset_qwen3.pt.zst --parts parts --out "$dest"
python3 tensor_parts.py join token_dataset_social_stream_200_qwen3.pt.zst --parts parts --out "$dest"
~~~

The helper checks the size and SHA-256 of each reassembled file. The compressed files total 10.52 GB. Keeping parts as well as both reassembled files requires twice that space. Unpacking requires a further 20.44 GB. From the neuron_server directory, first extract the code as above, then run

~~~sh
python3 -m pip install zstandard
python3 upstream_release/unpack_features.py --project-dir work/paper_neuron_experiments
~~~

The unpacker verifies the original byte sizes and hashes in [ARCHIVE_REPORT.json](upstream_release/ARCHIVE_REPORT.json). The [release checksums](upstream_release/SHA256SUMS) use the public copy of the code archive, which has provider settings, private paths and draft manuscript material removed. The selected checkpoint and feature tensors retain their original hashes. Live interventions require compatible model weights and a suitable runtime. See the [dependency notes](server_workflows/) for additional exploratory analyses.
