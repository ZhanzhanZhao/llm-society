# Neuron discovery and cross-task transfer in Qwen3-8B

The released discovery checkpoint contains 276 nonzero coefficients among 442,368 candidate FFN dimensions (36 layers × 12,288 dimensions). The selected dimensions span 31 layers. Of the nonzero coefficients, 149 are positive and 127 negative in the source-task classifier. Their signs describe the fitted source-task coefficients.

Figure S7 compares lasso regressions predicting the token-sharing proportion from the selected dimensions or from 1,000 random subsets of the same size. In the saved evaluation, the selected subset exceeded the best random subset on each of the five metrics.

| Held-out metric | Selected subset | Best of 1,000 random subsets | Favorable direction |
| --- | ---: | ---: | --- |
| R² | 0.975922406 | 0.962107956 | Higher |
| Pearson correlation | 0.987924457 | 0.981143027 | Higher |
| Mean squared error | 0.001852948 | 0.002916071 | Lower |
| Mean absolute error | 0.032702900 | 0.041771591 | Lower |
| Explained variance | 0.975931108 | 0.962142110 | Higher |

The author's `paper_neuron_experiments.tar.gz` contains the discovery checkpoint at `checkpoints/qwen3_lr_l1_10.pt` and the canonical comparison at `results/transfer/results.csv`, beneath its `paper_neuron_experiments/` directory. The similarly named `results_token_lr_social_200_10_1e-5.csv` is a companion export of the same comparison. The archive's `results/transfer/figures/sandbox_D_metrics_panel.pdf` is byte-identical to [the December figure](../../00_paper/pics/transfer.pdf). Comparing the stored vector coordinates against the CSV independently matched all five selected values and all 5,000 random markers within an absolute tolerance of 0.0000001 on their respective axes.

Run these commands from this directory. The first uses Python's standard library and verifies the contributor checksum, feature count, saved scores and figure identity. The second also reads the plotted points using `pypdf`. The third prints the selected zero-based layer and within-layer index and its fitted coefficient.

```bash
python verify_transfer.py
python verify_transfer.py --check-points
python verify_transfer.py --show-neurons
```

These checks read the saved fits. To refit the transfer models, the author's `tools/run_transfer.sh` uses the token-task feature tensor, a 20% test split, seed 1234 and lasso penalty 0.00001. The large feature tensors are unnecessary for verifying the reported scores and figure.
