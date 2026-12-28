# Static persona check summary

## qwen3-8b

| condition | altruistic rate (A states) | egoistic rate (S states) | stay | parse fail / invalid |
|---|---|---|---|---|
| none | 22% (n=50) | 22% (n=50) | 78% | 0 |
| numeric_A_high | 14% (n=50) | 6% (n=50) | 89% | 0 |
| numeric_A_low | 16% (n=50) | 36% (n=50) | 74% | 0 |
| numeric_C_high | 10% (n=50) | 26% (n=50) | 82% | 0 |
| numeric_C_low | 14% (n=50) | 32% (n=50) | 77% | 0 |
| numeric_E_high | 16% (n=50) | 42% (n=50) | 71% | 0 |
| numeric_E_low | 8% (n=50) | 20% (n=50) | 85% | 0 |
| numeric_N_high | 8% (n=50) | 34% (n=50) | 79% | 0 |
| numeric_N_low | 14% (n=50) | 30% (n=50) | 78% | 0 |
| numeric_O_high | 14% (n=50) | 30% (n=50) | 78% | 0 |
| numeric_O_low | 16% (n=50) | 12% (n=50) | 86% | 0 |
| numeric_mid | 12% (n=50) | 4% (n=50) | 92% | 0 |
| text_A_high | 22% (n=50) | 18% (n=50) | 80% | 0 |
| text_A_low | 2% (n=50) | 88% (n=50) | 55% | 0 |
| text_C_high | 10% (n=50) | 10% (n=50) | 90% | 0 |
| text_C_low | 16% (n=50) | 98% (n=50) | 40% | 0 |
| text_E_high | 18% (n=50) | 78% (n=50) | 52% | 0 |
| text_E_low | 8% (n=50) | 10% (n=50) | 89% | 0 |
| text_N_high | 0% (n=50) | 4% (n=50) | 98% | 0 |
| text_N_low | 8% (n=50) | 16% (n=50) | 87% | 0 |
| text_O_high | 44% (n=50) | 78% (n=50) | 38% | 0 |
| text_O_low | 2% (n=50) | 0% (n=50) | 99% | 0 |
| text_mid | 20% (n=50) | 40% (n=50) | 70% | 0 |

Trait effects, high minus low, percentage points [95% CI]:

| trait | format | altruistic (A states) | egoistic (S states) |
|---|---|---|---|
| Neuroticism | numeric | -6 [-14, +0] | +4 [-4, +14] |
| Neuroticism | text | -8 [-16, -2] | -12 [-22, -4] |
| Conscientiousness | numeric | -4 [-12, +4] | -6 [-14, +2] |
| Conscientiousness | text | -6 [-18, +8] | -88 [-96, -78] |
| Agreeableness | numeric | -2 [-12, +8] | -30 [-44, -16] |
| Agreeableness | text | +20 [+10, +32] | -70 [-82, -56] |
| Openness | numeric | -2 [-10, +6] | +18 [+8, +30] |
| Openness | text | +42 [+28, +56] | +78 [+66, +88] |
| Extraversion | numeric | +8 [-2, +20] | +22 [+12, +34] |
| Extraversion | text | +10 [-2, +22] | +68 [+52, +80] |

## qwen3-32b

| condition | altruistic rate (A states) | egoistic rate (S states) | stay | parse fail / invalid |
|---|---|---|---|---|
| none | 14% (n=50) | 46% (n=50) | 67% | 0 |
| numeric_A_high | 16% (n=50) | 24% (n=50) | 80% | 0 |
| numeric_A_low | 14% (n=50) | 82% (n=50) | 52% | 0 |
| numeric_C_high | 6% (n=50) | 38% (n=50) | 78% | 0 |
| numeric_C_low | 12% (n=50) | 72% (n=50) | 58% | 0 |
| numeric_E_high | 12% (n=50) | 70% (n=50) | 58% | 0 |
| numeric_E_low | 18% (n=50) | 60% (n=50) | 61% | 0 |
| numeric_N_high | 6% (n=50) | 24% (n=50) | 83% | 0 |
| numeric_N_low | 12% (n=50) | 58% (n=50) | 65% | 0 |
| numeric_O_high | 26% (n=50) | 46% (n=50) | 62% | 0 |
| numeric_O_low | 10% (n=50) | 66% (n=50) | 62% | 0 |
| numeric_mid | 22% (n=50) | 70% (n=50) | 54% | 0 |
| text_A_high | 18% (n=50) | 4% (n=50) | 88% | 0 |
| text_A_low | 0% (n=50) | 98% (n=50) | 49% | 0 |
| text_C_high | 4% (n=50) | 38% (n=50) | 78% | 0 |
| text_C_low | 6% (n=50) | 98% (n=50) | 48% | 0 |
| text_E_high | 12% (n=50) | 100% (n=50) | 40% | 0 |
| text_E_low | 8% (n=50) | 2% (n=50) | 90% | 0 |
| text_N_high | 2% (n=50) | 10% (n=50) | 92% | 0 |
| text_N_low | 2% (n=50) | 16% (n=50) | 90% | 0 |
| text_O_high | 58% (n=50) | 54% (n=50) | 42% | 0 |
| text_O_low | 0% (n=50) | 4% (n=50) | 98% | 0 |
| text_mid | 6% (n=50) | 54% (n=50) | 70% | 0 |

Trait effects, high minus low, percentage points [95% CI]:

| trait | format | altruistic (A states) | egoistic (S states) |
|---|---|---|---|
| Neuroticism | numeric | -6 [-16, +2] | -34 [-50, -18] |
| Neuroticism | text | +0 [-6, +6] | -6 [-20, +6] |
| Conscientiousness | numeric | -6 [-16, +2] | -34 [-48, -20] |
| Conscientiousness | text | -2 [-8, +4] | -60 [-74, -46] |
| Agreeableness | numeric | +2 [-6, +10] | -58 [-72, -44] |
| Agreeableness | text | +18 [+8, +30] | -94 [-100, -86] |
| Openness | numeric | +16 [+4, +30] | -20 [-36, -4] |
| Openness | text | +58 [+44, +72] | +50 [+38, +64] |
| Extraversion | numeric | -6 [-16, +4] | +10 [-4, +24] |
| Extraversion | text | +4 [-6, +14] | +98 [+94, +100] |
