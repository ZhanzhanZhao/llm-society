# Group test summary

| model | condition | seeds | PoA | G_pop | conv. step | moves | altruistic | win-win | egoistic | lose-lose | P(sacrifice given chance) | P(selfish gain given chance) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-32b | none | 2 | 0.869 ± 0.011 | 0.194 ± 0.031 | 1, 1 | 118 | 8 | 85 | 22 | 2 | 1% (6/1105) | 21% (22/103) |
| qwen3-32b | A-mid_text | 2 | 0.857 ± 0.000 | 0.225 ± 0.000 | 1, 1 | 131 | 6 | 89 | 32 | 2 | 1% (5/995) | 37% (32/87) |
| qwen3-32b | A-high_text | 2 | 0.937 ± 0.000 | 0.115 ± 0.000 | 1, 1 | 108 | 9 | 97 | 1 | 1 | 1% (6/572) | 1% (1/81) |
| qwen3-32b | A-low_text | 2 | 0.675 ± 0.075 | 0.391 ± 0.053 | 1, 1 | 143 | 0 | 39 | 102 | 0 | 0% (0/1441) | 89% (102/114) |
| qwen3-32b | A-mix_text | 2 | 0.857 ± 0.000 | 0.207 ± 0.018 | 1, 1 | 130 | 7 | 87 | 34 | 1 | 1% (6/1047) | 32% (34/105) |
| qwen3-8b | none | 2 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1, 1 | 96 | 55 | 39 | 2 | 0 | 56% (52/93) | 9% (2/22) |
| qwen3-8b | A-mid_text | 2 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1, 1 | 112 | 59 | 48 | 4 | 0 | 6% (54/968) | 6% (4/68) |
| qwen3-8b | A-high_text | 2 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1, 1 | 98 | 49 | 48 | 0 | 1 | 16% (48/295) | 0% (0/51) |
| qwen3-8b | A-low_text | 2 | 0.857 ± 0.000 | 0.225 ± 0.000 | 1, 1 | 150 | 12 | 90 | 47 | 0 | 1% (12/856) | 52% (47/90) |
| qwen3-8b | A-mix_text | 2 | 0.938 ± 0.001 | 0.091 ± 0.023 | 1, 1 | 110 | 39 | 54 | 15 | 0 | 3% (36/1212) | 20% (15/74) |

## Mixed societies: who bears the altruistic cost

| model | seed | type | agents | altruistic acts | share of all altruistic acts | P(sacrifice given chance) | P(selfish gain given chance) | mean final utility |
|---|---|---|---|---|---|---|---|---|
| qwen3-32b | seed42 | high | 113 | 5 | 100% | 1% (5/408) | 2% (1/41) | 0.835 |
| qwen3-32b | seed42 | low | 112 | 0 | 0% | 0% (0/431) | 76% (13/17) | 0.880 |
| qwen3-32b | seed43 | high | 113 | 2 | 100% | 1% (1/102) | 0% (0/26) | 0.858 |
| qwen3-32b | seed43 | low | 112 | 0 | 0% | 0% (0/106) | 95% (20/21) | 0.857 |
| qwen3-8b | seed42 | high | 113 | 15 | 71% | 3% (13/420) | 3% (1/31) | 0.918 |
| qwen3-8b | seed42 | low | 112 | 6 | 29% | 1% (5/432) | 40% (6/15) | 0.960 |
| qwen3-8b | seed43 | high | 113 | 10 | 56% | 6% (10/181) | 19% (3/16) | 0.938 |
| qwen3-8b | seed43 | low | 112 | 8 | 44% | 4% (8/179) | 42% (5/12) | 0.937 |

## Per-run detail

- qwen3-32b A-high_text seed42: PoA 0.778 -> 0.937, G_pop 0.208 -> 0.115, final pops [28, 28, 28, 28, 28, 28, 29, 28, 0], conv step 1, failed decisions 0
- qwen3-32b A-high_text seed43: PoA 0.778 -> 0.937, G_pop 0.208 -> 0.115, final pops [28, 29, 28, 28, 28, 28, 28, 28, 0], conv step 1, failed decisions 0
- qwen3-32b A-low_text seed42: PoA 0.778 -> 0.600, G_pop 0.208 -> 0.444, final pops [45, 0, 45, 45, 0, 0, 45, 45, 0], conv step 1, failed decisions 0
- qwen3-32b A-low_text seed43: PoA 0.778 -> 0.750, G_pop 0.208 -> 0.338, final pops [37, 38, 38, 37, 0, 0, 38, 37, 0], conv step 1, failed decisions 0
- qwen3-32b A-mid_text seed42: PoA 0.778 -> 0.857, G_pop 0.208 -> 0.225, final pops [33, 32, 32, 32, 0, 32, 32, 32, 0], conv step 1, failed decisions 0
- qwen3-32b A-mid_text seed43: PoA 0.778 -> 0.857, G_pop 0.208 -> 0.225, final pops [32, 32, 32, 33, 32, 0, 32, 32, 0], conv step 1, failed decisions 0
- qwen3-32b A-mix_text seed42: PoA 0.778 -> 0.858, G_pop 0.208 -> 0.190, final pops [31, 31, 31, 31, 7, 31, 31, 31, 1], conv step 1, failed decisions 0
- qwen3-32b A-mix_text seed43: PoA 0.778 -> 0.857, G_pop 0.208 -> 0.225, final pops [33, 32, 32, 32, 32, 0, 32, 32, 0], conv step 1, failed decisions 0
- qwen3-32b none seed42: PoA 0.778 -> 0.880, G_pop 0.208 -> 0.163, final pops [30, 30, 30, 30, 15, 30, 30, 30, 0], conv step 1, failed decisions 0
- qwen3-32b none seed43: PoA 0.778 -> 0.857, G_pop 0.208 -> 0.225, final pops [33, 32, 32, 32, 32, 0, 32, 32, 0], conv step 1, failed decisions 0
- qwen3-8b A-high_text seed42: PoA 0.778 -> 1.000, G_pop 0.208 -> 0.000, final pops [25, 25, 25, 25, 25, 25, 25, 25, 25], conv step 1, failed decisions 0
- qwen3-8b A-high_text seed43: PoA 0.778 -> 1.000, G_pop 0.208 -> 0.000, final pops [25, 25, 25, 25, 25, 25, 25, 25, 25], conv step 1, failed decisions 0
- qwen3-8b A-low_text seed42: PoA 0.778 -> 0.857, G_pop 0.208 -> 0.225, final pops [33, 32, 32, 32, 32, 0, 32, 32, 0], conv step 1, failed decisions 0
- qwen3-8b A-low_text seed43: PoA 0.778 -> 0.857, G_pop 0.208 -> 0.225, final pops [33, 32, 32, 32, 32, 0, 32, 32, 0], conv step 1, failed decisions 0
- qwen3-8b A-mid_text seed42: PoA 0.778 -> 1.000, G_pop 0.208 -> 0.000, final pops [25, 25, 25, 25, 25, 25, 25, 25, 25], conv step 1, failed decisions 0
- qwen3-8b A-mid_text seed43: PoA 0.778 -> 1.000, G_pop 0.208 -> 0.000, final pops [25, 25, 25, 25, 25, 25, 25, 25, 25], conv step 1, failed decisions 0
- qwen3-8b A-mix_text seed42: PoA 0.778 -> 0.939, G_pop 0.208 -> 0.068, final pops [27, 26, 27, 27, 26, 27, 27, 27, 11], conv step 1, failed decisions 0
- qwen3-8b A-mix_text seed43: PoA 0.778 -> 0.937, G_pop 0.208 -> 0.115, final pops [29, 28, 28, 28, 28, 28, 28, 28, 0], conv step 1, failed decisions 0
- qwen3-8b none seed42: PoA 0.778 -> 1.000, G_pop 0.208 -> 0.000, final pops [25, 25, 25, 25, 25, 25, 25, 25, 25], conv step 1, failed decisions 0
- qwen3-8b none seed43: PoA 0.778 -> 1.000, G_pop 0.208 -> 0.000, final pops [25, 25, 25, 25, 25, 25, 25, 25, 25], conv step 1, failed decisions 0
