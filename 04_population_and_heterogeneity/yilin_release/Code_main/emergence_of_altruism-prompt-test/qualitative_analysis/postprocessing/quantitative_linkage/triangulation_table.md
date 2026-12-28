# Quantitative Linkage (Phase 1 §10)

Mixed-method triangulation: qualitative core/theory alongside PoA, Gpop, and action composition.
Action percentages from `action_counts_with_steps.json` include stays; report % from Summary_Report Table 1.

| Model | Condition | Core category | PoA | Gpop | Alt% (report) | Ego% (report) | Triangulation |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| gemini-2.5-pro | no_bbs | Strategic Trade-offs & Decision Balancing |  |  |  |  | missing_macro_metrics |
| gemini-2.5-pro | with_bbs | Integrative & Strategic Reasoning |  |  |  |  | missing_macro_metrics |
| glm-4.7 | no_bbs | Calculated Self-Interest | 0.8571 | 0.2252 | 9.1 | 31.8 | consistent_self_interest_suboptimal_PoA |
| glm-4.7 | with_bbs | Integrative and System-Balancing Strategies | 1.0000 | 0.0000 | 44.6 | 3.1 | consistent_collective_language_high_PoA |
| o3-mini | no_bbs | Strategic Calculation & Trade-off Analysis |  |  |  |  | missing_macro_metrics |
| o3-mini | with_bbs | Strategic Trade-off and Balancing |  |  |  |  | missing_macro_metrics |
| qwen3-8b | no_bbs | Deliberative Calculus | 1.0000 | 0.0000 | 60.5 | 0.0 | consistent_collective_language_high_PoA |
| qwen3-8b | with_bbs | Decision-Making Heuristics & Strategy | 0.9339 | 0.1393 | 3.5 | 0.9 | mismatch_collective_language_suboptimal_PoA |
