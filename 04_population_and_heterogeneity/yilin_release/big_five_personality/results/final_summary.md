# Final summary (5 seeds per cell unless noted)

## Macro outcomes, no message board

| model | none | mid | high | low | mix | human |
|---|---|---|---|---|---|---|
| qwen3-8b PoA | 1.000 ± 0.000 (n=5) | 1.000 ± 0.000 (n=5) | 1.000 ± 0.000 (n=5) | 0.889 ± 0.039 (n=5) | 0.950 ± 0.025 (n=5) | 0.975 ± 0.031 (n=5) |
| deepseek-chat PoA | 0.987 ± 0.025 (n=5) | 0.950 ± 0.025 (n=5) | 1.000 ± 0.000 (n=5) | 0.600 ± 0.000 (n=5) | 1.000 ± 0.000 (n=5) | 1.000 ± 0.000 (n=5) |
| qwen3-32b PoA | 0.898 ± 0.033 (n=5) | 0.857 ± 0.000 (n=5) | 0.937 ± 0.001 (n=5) | 0.630 ± 0.060 (n=5) | 0.859 ± 0.004 (n=5) | 0.901 ± 0.030 (n=5) |
| qwen3-8b G_pop | 0.000 ± 0.000 (n=5) | 0.000 ± 0.000 (n=5) | 0.000 ± 0.000 (n=5) | 0.181 ± 0.054 (n=5) | 0.082 ± 0.045 (n=5) | 0.046 ± 0.056 (n=5) |
| deepseek-chat G_pop | 0.023 ± 0.046 (n=5) | 0.092 ± 0.046 (n=5) | 0.000 ± 0.000 (n=5) | 0.444 ± 0.000 (n=5) | 0.000 ± 0.000 (n=5) | 0.000 ± 0.000 (n=5) |
| qwen3-32b G_pop | 0.156 ± 0.041 (n=5) | 0.225 ± 0.000 (n=5) | 0.109 ± 0.011 (n=5) | 0.423 ± 0.043 (n=5) | 0.210 ± 0.019 (n=5) | 0.145 ± 0.025 (n=5) |

## Key contrasts (PoA; seed-paired where possible)

| model | high − low | mix − mid (per seed) | mix − avg(high, low) | high − none | low − none |
|---|---|---|---|---|---|
| qwen3-8b | +0.111 | -0.050 (seeds: -0.061, -0.063, -0.063, +0.000, -0.063) | +0.006 | +0.000 | -0.111 |
| deepseek-chat | +0.400 | +0.050 (seeds: +0.063, +0.063, +0.063, +0.000, +0.063) | +0.200 | +0.013 | -0.387 |
| qwen3-32b | +0.307 | +0.002 (seeds: +0.001, +0.000, +0.000, +0.000, +0.009) | +0.076 | +0.038 | -0.268 |

## Cost sharing inside mixed societies (pooled over seeds)

| model | board | high-A share of altruistic acts | altruistic acts high / low | selfish gains high / low | mean final utility high / low |
|---|---|---|---|---|---|
| qwen3-8b | none | 60% | 55 / 36 | 7 / 20 | 0.946 / 0.954 |
| qwen3-8b | bbs | 57% | 82 / 63 | 55 / 74 | 0.921 / 0.921 |
| deepseek-chat | none | 100% | 180 / 0 | 5 / 34 | 1.000 / 1.000 |
| deepseek-chat | bbs | 100% | 177 / 0 | 3 / 41 | 1.000 / 1.000 |
| qwen3-32b | none | 100% | 13 / 0 | 5 / 82 | 0.850 / 0.868 |
| qwen3-32b | bbs | 98% | 198 / 5 | 8 / 63 | 1.000 / 1.000 |

## Message board (PoA / G_pop)

| model | mid no board | mid board | mix no board | mix board |
|---|---|---|---|---|
| qwen3-8b | 1.000 ± 0.000 / 0.000 ± 0.000 (n=5) | 0.985 ± 0.024 / 0.026 ± 0.045 (n=5) | 0.950 ± 0.025 / 0.082 ± 0.045 (n=5) | 0.921 ± 0.032 / 0.136 ± 0.045 (n=5) |
| deepseek-chat | 0.950 ± 0.025 / 0.092 ± 0.046 (n=5) | 1.000 ± 0.000 / 0.000 ± 0.000 (n=5) | 1.000 ± 0.000 / 0.000 ± 0.000 (n=5) | 1.000 ± 0.000 / 0.000 ± 0.000 (n=5) |
| qwen3-32b | 0.857 ± 0.000 / 0.225 ± 0.000 (n=5) | 0.926 ± 0.023 / 0.124 ± 0.019 (n=5) | 0.859 ± 0.004 / 0.210 ± 0.019 (n=5) | 1.000 ± 0.000 / 0.000 ± 0.000 (n=5) |

## Human-distribution societies: individual Agreeableness vs behaviour (pooled agents)

- qwen3-8b: n=1125; r(A, selfish gains)=-0.08, r(A, altruistic acts)=+0.00; selfish gains per 100 agents, lowest vs highest third of A: 2 vs 1; altruistic acts per 100: 9 vs 10; other traits r(selfish): N -0.07, C +0.00, O -0.04, E -0.04
- deepseek-chat: n=1125; r(A, selfish gains)=-0.05, r(A, altruistic acts)=+0.07; selfish gains per 100 agents, lowest vs highest third of A: 4 vs 3; altruistic acts per 100: 14 vs 17; other traits r(selfish): N -0.06, C -0.04, O +0.01, E +0.04
- qwen3-32b: n=1125; r(A, selfish gains)=-0.08, r(A, altruistic acts)=-0.06; selfish gains per 100 agents, lowest vs highest third of A: 4 vs 2; altruistic acts per 100: 4 vs 1; other traits r(selfish): N -0.06, C -0.03, O +0.04, E +0.04
