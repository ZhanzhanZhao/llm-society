# Table S9 · Information access and prompt design

Run the following command from the repository root with Python 3.9 or later. It checks all three CSV files using the bundled data and the Python standard library. No API calls, model weights or additional downloads are needed.

```sh
python3 02_robustness/information_access/table_s9/reproduce.py
```

Add `--out outputs/table_s9` to write a new set of files. The default command leaves the files unchanged and reports an error if the results differ.

## Which runs enter the table?

[Table S9 data](table_s9.csv) contains 24 runs. Each row gives both recovery `R` (panel A) and altruistic-sacrifice bias in percentage points (panel B). There is one run per combination of model, prompt, board condition and visibility. The same standard Qwen3-8B runs serve as controls for both prompt variants.

- Qwen3-8B used the standard, rephrased and reordered prompts. o3-mini used the standard prompt. Each was tested with full, neighborhood and own-block visibility, with and without a public message board.
- All runs used GSD 1, the same initial block populations and seed 42 for turn order. These runs belong to the information-access experiment. The ten-run averages in Table S2 come from a separate experiment.
- `source=summary` corresponds to an asterisk. Only the initial state and summary counts survive for the two standard Qwen3-8B runs with full visibility. `capped=True` corresponds to a dagger and indicates that the run reached the 12-round limit before stabilization.
- [The caption comparison](standard_visibility.csv) compares full and own-block visibility for four models under the standard prompt. It includes DeepSeek-Reasoner and Gemini 3.1 Flash-Lite (High). Sacrifice bias was lower in all eight comparisons and recovery was lower in six.

## Why the bias changed sign

[Full visibility without a board](qwen_full_no_board.csv) gives the counts underlying the discussion of Qwen3-8B. Each run lasted 900 turns. Reordering yielded one more sacrifice than the standard prompt, but residents encountered many more opportunities to make one.

| Prompt | Sacrifices / eligible turns | Observed | Uniform choice | Bias (pp) | Block 8 was the only sacrifice | Stayed on those turns |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 24 / 49 | 49.0% | 22.2% | +26.8 | unavailable | unavailable |
| Rephrased | 15 / 247 | 6.1% | 15.5% | −9.4 | 221 / 247 | 210 / 221 |
| Reordered | 25 / 377 | 6.6% | 17.0% | −10.4 | 351 / 377 | 330 / 351 |

In the rephrased run, block 8 emptied on turn 358 and ended empty. In the reordered run, it ended with 25 residents. The columns `stays`, `entries` and `other_moves` partition the turns when entering block 8 was the only available sacrifice. An empty `first_empty_turn` in a replay means that the block never emptied. The standard run has no turn-level observations, so its block-specific fields are blank. One run per condition cannot establish how consistently wording affects behavior.

The [rephrased prompt](../source/snapshots/prompt_robustness_20261021/packages/paraphrase/sim/src/prompts.py) changed the social context, decision rule and request for an explanation. The [reordered prompt](../source/snapshots/prompt_robustness_20261021/packages/reordered/sim/src/prompts.py) put collective utility ahead of personal utility and the decision rules ahead of history and options. See the [standard prompt](../source/snapshots/qwen_original/sim/src/prompts.py) and [exact edits](../source/snapshots/prompt_robustness_20261021/prepare.py#L31-L56).

## Recalculation and source records

[turns.csv.gz](turns.csv.gz) contains 43,875 simulated decisions from the 34 optional-board runs with trajectories. It records the run, one-based turn number, origin, executed destination and nine pre-choice populations (`n0` through `n8`). The 34 runs include 22 shown in the table and 12 for the two additional models. The [run summaries](../visibility_wording_measures.json) supply the recorded endpoint rounds, reference measurements and the two summary-only controls. We exclude the separate mandatory reporting protocol.

The script applies the [main choice classification](../../../01_main_experiment/code/conditional_probability.py) to all feasible destinations, including those with hidden consequences. It excludes executed moves with zero change in either utility. On each remaining turn with a sacrifice available, uniform choice assigns sacrifice a probability equal to the number of sacrifice destinations divided by the number of strict move options plus one stay. Bias equals the observed selection rate minus the average of those probabilities, in percentage points. Staying and unsuccessful attempts to enter full blocks count as nonselection. [Recovery](../../../01_main_experiment/code/welfare_recovery.py) uses the recorded convergence endpoint or the last round when applicable.

To verify the compact records against the [original replay archive](https://github.com/ZhanzhanZhao/llm-society/releases/download/data-v1/replay_inputs.zip), download it and pass its path to the script. It verifies the SHA-256 digest against [DATASETS.json](../../../DATASETS.json), extracts only the city states and choices, checks the two summary controls, and compares the reconstructed records and tables with the bundled files.

```sh
python3 02_robustness/information_access/table_s9/reproduce.py --archive /path/to/replay_inputs.zip
```
