# Neuron workflows

The [main code](paper_neuron_experiments_20261026/) and [extra experiments](extra_neuron_experiments_20261026/) are available here for inspection. Use the [neuron guide](../) to install and extract the self-contained paper workflow with its saved results and checkpoint. The larger records for the extra experiments are installed by the same data downloader. Model weights are external. Some additional exploratory scripts depend on separately generated features or caches described in the dependency inventory.

## External data and model weights

The [dependency inventory](external_dependencies.csv) lists the original link locations. Its identifiers group links that point to the same target. On the verification date all 21 links resolved to 19 distinct targets, totaling **175.73 GB** at their original sizes. The two tensors already in the release account for **20.44 GB** after decompression. The remaining **155.29 GB** comprise **17.22 GB** for the server's Qwen3-8B model directory and **138.08 GB** of project-specific additional experimental data.

Qwen distributes Qwen3-8B publicly. The exact revision and byte identity of the server’s model directory were not checked against that public release. [Official model files](https://huggingface.co/Qwen/Qwen3-8B)

The custom external tensors, activation arrays and caches reside on the provider's storage. Retrieval requires access to the running SSH service and the corresponding files, or a separate copy. Their link names alone do not preserve the contents. No public download or future retention was established for these files.
