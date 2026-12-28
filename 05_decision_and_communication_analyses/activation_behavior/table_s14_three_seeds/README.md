# Table S14 — Block choices after public posts

These are the 12 Qwen3-8B intervention runs in [Fig. S6B and C](../fig_s6_three_seeds/). Each seed (512, 42, 43) has one run with each activation multiplier λ (0 silenced, 1 unchanged, 2 moderate amplification, 3 strong amplification). Panel A illustrates a separate run.

## Reproduce the table

From this directory, run the following command with Python 3.8 or later. Only the standard library is needed. No external downloads or model calls are required.

```sh
python3 reproduce.py
```

The script writes five CSVs to `reproduced/`. Use `--out DIRECTORY` to choose another destination. It reads the original resident histories from `../../neuron_server/upstream_release/paper_neuron_experiments.tar.gz`, using the archive paths in [run_endpoints.csv](../fig_s6_three_seeds/run_endpoints.csv). It reconstructs turn order, checks the population of every block at each decision and verifies final populations, recovery and Gini against the figure. It also compares every decision for seed 512 with the [earlier diagnostics](../message_following_diagnostics/decision_level.csv). An optional `--check-seed42 PATH` accepts an earlier decision file in that format.

## What the table measures

The focal block is the one the first public poster chose or favored. We read the first posts and recorded the block IDs in `FOCAL`. The script checks the ID against the author's choice and the post text. The first posts for seed 43 at λ = 0 and 1 describe alternatives but both favor block 1. At seed 512 and λ = 3, the poster indicated a plan to stay in block 2.

An exposure is a decision for which the first post was visible and the focal block already contained at least 25 residents. The rate is 100 × (entries + stays) / exposures. An entry means moving into the focal block. A stay means remaining there. The denominator includes decisions when the block was full, even though residents from other blocks could no longer enter. This descriptive measure cannot establish that a resident acted because of a post.

No post appeared for seed 42 at λ = 3. The CSV records zero exposures and a blank rate. The manuscript uses dashes for the message-related fields and retains the final outcomes. The 11 defined rates cover three seeds at each of λ = 0, 1 and 2 and two at λ = 3.

## Files

- [table_s14.csv](table_s14.csv) reports one row per run. Counts at half capacity and full capacity are subsets of exposures. Final R and population Gini refer to the last recorded decision.
- [first_posts.csv](first_posts.csv) gives the first visible post, the poster's chosen block and the first decision at which the post was visible.
- [decisions.csv](decisions.csv) contains the 9,900 decisions in order within runs. Decision numbers start at 1. Block IDs run from 0 to 8. All selection indicators require exposure.
- [first_round.csv](first_round.csv) restricts behavior counts to the first 225 decisions of each run. The final outcome columns still refer to the complete runs. See the [figure notes](../fig_s6_three_seeds/README.md) for stopping criteria.
- [means.csv](means.csv) weights each defined run rate equally within each multiplier and time window. SEM in percentage points is the sample SD divided by the square root of the number of defined rates. Compare each intervention with λ = 1 for the same seed using the individual rows.
