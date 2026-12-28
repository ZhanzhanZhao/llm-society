# Qualitative Results Comparison (Lexicon + TF-IDF)

Methods: (1) lexicon theme tagging of open codes into five buckets (multi-label); (2) TF-IDF cosine similarity on open-code bags and on Selective Coding theories; (3) per-model `with_bbs − no_bbs` theme-share deltas.

Conditions compared: 8

## 1. Theme shares by model and condition

| Model | Condition | self_interest | collective | social_influence | tradeoff_strategy | system_state |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gemini-2.5-pro | no_bbs | 0.295 | 0.384 | 0.036 | 0.125 | 0.161 |
| gemini-2.5-pro | with_bbs | 0.167 | 0.344 | 0.167 | 0.144 | 0.178 |
| glm-4.7 | no_bbs | 0.380 | 0.307 | 0.104 | 0.086 | 0.123 |
| glm-4.7 | with_bbs | 0.309 | 0.390 | 0.138 | 0.049 | 0.114 |
| o3-mini | no_bbs | 0.331 | 0.353 | 0.079 | 0.151 | 0.086 |
| o3-mini | with_bbs | 0.310 | 0.398 | 0.152 | 0.082 | 0.058 |
| qwen3-8b | no_bbs | 0.400 | 0.362 | 0.019 | 0.105 | 0.114 |
| qwen3-8b | with_bbs | 0.345 | 0.305 | 0.057 | 0.121 | 0.172 |

## 2. Communication effect (with_bbs − no_bbs theme share)

| Model | Δ self_interest | Δ collective | Δ social_influence | Δ tradeoff_strategy | Δ system_state |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemini-2.5-pro | -0.128 | -0.039 | +0.131 | +0.019 | +0.017 |
| glm-4.7 | -0.071 | +0.083 | +0.034 | -0.037 | -0.009 |
| o3-mini | -0.021 | +0.045 | +0.073 | -0.069 | -0.028 |
| qwen3-8b | -0.055 | -0.057 | +0.038 | +0.016 | +0.058 |

- Largest **social_influence** increase: `gemini-2.5-pro` (+0.131)
- Largest **collective** increase: `glm-4.7` (+0.083)
- Largest **self_interest** decrease: `gemini-2.5-pro` (-0.128)

## 3. Within-model condition similarity (no_bbs vs with_bbs)

| Model | Open-code TF-IDF sim | Theory TF-IDF sim |
| --- | ---: | ---: |
| gemini-2.5-pro | 0.781 | 0.166 |
| glm-4.7 | 0.876 | 0.219 |
| o3-mini | 0.874 | 0.325 |
| qwen3-8b | 0.771 | 0.298 |

## 4. Cross-condition theory similarity extremes

- Most similar theories: `glm-4.7|no_bbs` ↔ `qwen3-8b|no_bbs` (cosine=0.372)
- Least similar theories: `gemini-2.5-pro|no_bbs` ↔ `qwen3-8b|with_bbs` (cosine=0.164)
- Most similar open-code bags: `glm-4.7|no_bbs` ↔ `o3-mini|no_bbs` (cosine=0.902)
- Least similar open-code bags: `gemini-2.5-pro|with_bbs` ↔ `qwen3-8b|with_bbs` (cosine=0.680)

## 5. Core categories (Selective Coding)

| Model | Condition | Core category |
| --- | --- | --- |
| gemini-2.5-pro | no_bbs | Strategic Trade-offs & Decision Balancing |
| gemini-2.5-pro | with_bbs | Integrative & Strategic Reasoning |
| glm-4.7 | no_bbs | Calculated Self-Interest |
| glm-4.7 | with_bbs | Integrative and System-Balancing Strategies |
| o3-mini | no_bbs | Strategic Calculation & Trade-off Analysis |
| o3-mini | with_bbs | Strategic Trade-off and Balancing |
| qwen3-8b | no_bbs | Deliberative Calculus |
| qwen3-8b | with_bbs | Decision-Making Heuristics & Strategy |

## 6. Brief comparative takeaways

- Public communication increases the relative share of social-influence open codes most for: `gemini-2.5-pro`, `o3-mini`, `qwen3-8b`.
- `glm-4.7` shows the strongest rise in collective-themed codes (+0.083 share).
- Induced theories are most stable across board presence for `o3-mini` (theory cosine=0.325), and shift most for `gemini-2.5-pro` (theory cosine=0.166).
- GLM-4.7 core category shifts from “Calculated Self-Interest” (no board) to “Integrative and System-Balancing Strategies” (with board), consistent with an Adaptive Egoist narrative of communication-sensitive reorientation.
- Gemini-2.5-pro remains strategy/integration-centered (“Strategic Trade-offs & Decision Balancing” → “Integrative & Strategic Reasoning”), aligning with a relatively stable Altruistic Optimizer decision logic.
