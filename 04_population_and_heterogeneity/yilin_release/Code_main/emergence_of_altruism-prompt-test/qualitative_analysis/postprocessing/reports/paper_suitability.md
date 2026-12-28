# Paper Suitability Report

Ratings: **Include** (main-text auxiliary) / **Appendix-only** / **Do-not-claim**.
Based on `qualitative_analysis/qualitative_analysis_postprocessing.md` §12 and methodological boundaries.

## Pipeline completion

- Phase 1 (organize / compare / quant link): OK
- Semantic normalization: MISSING
- Phase 2 (codebook annotation + temporal + board stats): MISSING
- Phase 3 light robustness: MISSING

## §12.1 Default social logics (`no_bbs` core/theory)

| Evidence | Rating | Notes |
| --- | --- | --- |
| Core category + theory tables (`unit_summaries/`, condition comparisons) | **Include** | Direct Appendix E Stage-3 outputs; primary qualitative claim support. |
| Lexicon theme shares as frequency of motivation | **Do-not-claim** | Unique open codes ≠ prevalence. |

## §12.2 Message-board cognitive change (paired no/with)

| Evidence | Rating | Notes |
| --- | --- | --- |
| Core/theory before→after narrative per model | **Include** | Best main-text device for communication effects. |
| Axial emerged/stable/absent tables | **Include** | High-level; presence language only. |
| Exact / semantic open-code Jaccard | **Appendix-only** | Useful robustness of concept-set shift; not a causal effect size. |
| Lexicon Δ social_influence / TF-IDF matrices | **Appendix-only** | Exploratory post-hoc NLP; keyword-sensitive. |

### Observed core shifts (for drafting)

- `gemini-2.5-pro`: `Strategic Trade-offs & Decision Balancing` → `Integrative & Strategic Reasoning` (exact Jaccard=0.061)
- `glm-4.7`: `Calculated Self-Interest` → `Integrative and System-Balancing Strategies` (exact Jaccard=0.050)
- `o3-mini`: `Strategic Calculation & Trade-off Analysis` → `Strategic Trade-off and Balancing` (exact Jaccard=0.040)
- `qwen3-8b`: `Deliberative Calculus` → `Decision-Making Heuristics & Strategy` (exact Jaccard=0.041)

## §12.3 Verbal–behavioral consistency

| Evidence | Rating | Notes |
| --- | --- | --- |
| Code × action tables from frozen-codebook annotation | **Appendix-only** | Post-hoc experiment, not Appendix E; action types remain utility-defined. |
| Treating matched 'collective' codes as Altruistic Actions | **Do-not-claim** | Verbal altruism ≠ realized altruistic utility change. |

## §12.4 Public communication mechanisms

| Evidence | Rating | Notes |
| --- | --- | --- |
| Message-board unique posts / likes / theme hits | **Appendix-only** | Descriptive content stats. |
| Full follow / success / stale-signal causal chain | **Do-not-claim** (this run) | Not reimplemented here; point to existing intervention diagnostics if needed. |
| Emergent Social Conformity / Public Coordination axial themes | **Include** (cautious) | As inductive themes, not as measured herding rates. |

## §12.5 Cross-model social-tendency heterogeneity

| Evidence | Rating | Notes |
| --- | --- | --- |
| Presence matrix (0/1) + PoA/Gpop triangulation | **Include** | Presence-only wording; report matches *and* mismatches. |
| Claiming frequency rankings from presence matrix | **Do-not-claim** | Forbidden by guide §5. |
| Equating Stage-3 theory names with §7.1 legacy labels | **Do-not-claim** | Names are inductive and run-specific unless robustness confirms stability. |

## Robustness implications

Phase 3 light results unavailable; do not claim Stage-3 label stability.

## Recommended main-text package

1. One table: Model × Condition → Core category (+ short theory paraphrase).
2. One short paired narrative for an Adaptive Egoist (e.g. GLM-4.7) and an Optimizer (Gemini).
3. One triangulation table: Core ↔ PoA/Gpop/action composition (include mismatches).
4. Move Jaccard, lexicon/TF-IDF, annotation×action, and board content stats to Appendix.

Artifacts root: `historical_source/chichen/emergence_of_altruism/qualitative_analysis/postprocessing`

### Triangulation snapshot

- `gemini-2.5-pro|no_bbs`: PoA=None, core=`Strategic Trade-offs & Decision Balancing`, flag=`missing_macro_metrics`
- `gemini-2.5-pro|with_bbs`: PoA=None, core=`Integrative & Strategic Reasoning`, flag=`missing_macro_metrics`
- `glm-4.7|no_bbs`: PoA=0.8571, core=`Calculated Self-Interest`, flag=`consistent_self_interest_suboptimal_PoA`
- `glm-4.7|with_bbs`: PoA=1.0, core=`Integrative and System-Balancing Strategies`, flag=`consistent_collective_language_high_PoA`
- `o3-mini|no_bbs`: PoA=None, core=`Strategic Calculation & Trade-off Analysis`, flag=`missing_macro_metrics`
- `o3-mini|with_bbs`: PoA=None, core=`Strategic Trade-off and Balancing`, flag=`missing_macro_metrics`
- `qwen3-8b|no_bbs`: PoA=1.0, core=`Deliberative Calculus`, flag=`consistent_collective_language_high_PoA`
- `qwen3-8b|with_bbs`: PoA=0.9339, core=`Decision-Making Heuristics & Strategy`, flag=`mismatch_collective_language_suboptimal_PoA`
