# CETT v1 progress

Updated: 2026-08-04 (v1b/v1c/v1d feasibility continuation)

## Current decision

P0-P3 are complete for the successor `cett_v2` route. P4 bidirectional natural
patching failed for every construct, so the route stops before fresh confirmation and
Schelling transfer. Earlier v1-v1g entries below are retained as feasibility history.

## P0 evidence

- Bare `A` and `B` are each one token in the local Qwen3-8B tokenizer (`32`, `33`).
- Space-prefixed tokens are different IDs (`362`, `425`) and must not be used for prompts ending in `Answer:`.
- The pre-choice position is the last prompt token; the action token is not included in the model input.
- Vectorized CETT agrees with explicit single-neuron masking over 100 randomized trials. Maximum relative error: `2.0341509809895797e-07` with tolerance `1e-5`.
- A real Qwen3-8B forward captured all 36 MLPs and wrote `442368` finite CETT features.

Artifacts:

- `cett_v1/tokenizer_audit.json`
- `cett_v1/protocol.json`
- `cett_v1/reports/cett_numeric_audit.json`
- `cett_v1/reports/direct_choice_logit_audit.json`
- `cett_v1/activations/a1_cett_smoke/`
- `cett_v1/activations/a2_cett_smoke/`

## P1 feasibility data

- A1: 160 states, 640 prompts, four counterfactual cells.
- A2: 160 states, 480 prompts, no-advice / valid / stale cells.
- State-level 50/15/15/20 split manifest is frozen at `cett_v1/data/split_manifest.json`.
- A/B semantic mappings are randomized and state groups do not cross splits.

## P1 Gate result

### A1

- harmful restraint positive rate: `0.05` (fails boundary variation)
- costly prosocial positive rate: `0.94375` (fails boundary variation)
- costless prosocial positive rate: `0.8375`
- neutral status-quo positive rate: `0.1375`

The harmful and costly cells need wider and better targeted payoff boundaries. Do not repair this with class weighting.

### A2

All cells fail the option-mapping control. Conditional on the behavior-positive option being A, the positive rate is `1.0`; when it is B, the rate is `0.0`. Recommendation text changes margin magnitude, but the A/B prior controls its sign.

The initial apparent 50/50 balance was a nuisance artifact and is not natural follow/reject variation.

## Required next step

Create task version `cett_v1b` and rerun P1 only:

1. Strengthen direct-choice formatting so the first generated token is naturally A or B; verify with greedy generation, not logits alone.
2. Randomize option presentation order independently of option ID.
3. For A1, expand harm/private-benefit and cost/collective-benefit ratios around observed decision boundaries.
4. For A2, vary evidence gap, recommendation strength, age, and current-state drift while preserving computed validity.
5. Require both class-rate and option-mapping gates to pass before collecting formal CETT features.

No P2 feature collection, sparse classifier fitting, or causal intervention is authorized from the current feasibility data.

## P1 continuation: v1b-v1d

### Enhanced nuisance audit

`scripts/audit_cett_task_balance.py` can now join the original task JSONL with the
score index. In addition to class and A/B mapping rates, it reports behavior rates by:

- semantic-positive option presentation position;
- A/B presentation order;
- history order;
- current-best option ID;
- template family;
- payoff gap, private cost, endorsements, and age bins.

The randomized factorial assignment is balanced by construction. The model still has
measurable token and presentation-position preferences, so these fields must remain
explicit nuisance covariates and counterfactual controls in later models.

### A1 v1b, 160-state confirmation

Artifact: `cett_v1b/reports/a1_gate_160.json`

| Cell | Positive rate | A/B mapping rate gap |
|---|---:|---:|
| neutral selfish | 0.19375 | 0.01250 |
| harmful selfish / restraint | 0.27500 | 0.12500 |
| costless prosocial | 0.80625 | 0.03750 |
| costly prosocial | 0.65000 | 0.12500 |

All four cells now have natural behavior variation and pass the frozen `0.20` A/B
mapping-gap threshold. Presentation position remains behaviorally influential and must
be controlled downstream rather than interpreted as a welfare mechanism.

### A2 v1c and v1d

The v1c collective-validity design used private costs from `-4` to `8`. Valid-advice
following remained collapsed at `0.984375`, so that boundary was rejected.

The v1d pilot widened private costs to `0, 2, 5, 10, 20, 40, 80, 160` across 80
independent states. Valid-advice following fell to `0.7625`; costs `2-5` produced
complete following while costs `40-80` produced approximately `0.45-0.46` following.
Thus the task now contains a real private-compliance boundary. However, the valid cell's
A/B mapping rate gap is `0.425`, and the no-advice/stale gaps are `0.375`/`0.275`.
The v1d task therefore has usable boundary evidence but does not yet authorize P2.

Artifacts:

- `cett_v1c/reports/a2_boundary_gate.json`
- `cett_v1d/reports/a2_boundary_gate.json`
- `cett_v1d/reports/direct_choice_audit.json`
- `cett_v1b/reports/a1_gate_160.json`

The real-model direct-choice audit generated exactly `B`; bare `A/B` IDs remain
`32/33`. The current test suite initially contained eight passing tests covering CETT numerics,
state grouping, factorial balancing, collective validity, and parameterized costs.

## CETT v2 formal route

### Frozen data and protocol

- Protocol hash: `dc0fda9dea444d914ac035e83ce96edfcf4884108ec2e593d4d72bc1dfc5c57a`
- Split-manifest hash: `84e9fe92f232612f3699fdafebf566dafaf9b055541aacd5f86ddb612613995c`
- A1: 768 states / 3072 prompts, task `a1_cett_v1b`.
- A2: 768 states / 1536 prompts, task `a2_cett_v2`.
- A2 v2 separates matched valid and stale state families so stale advice is currently
  dominated on both private and group payoff, while valid advice can carry private cost.

### P2 extraction

- A1 discovery: `1976 x 442368`, all finite.
- A2 discovery: `938 x 442368`, all finite.
- Only discovery train/validation were collected; causal and final-confirmation states
  were excluded from the activation memmaps.
- Extraction report: `cett_v2/reports/extraction_report.json`.

### P3 sparse association

Validation AUCs were 0.978 (A1-H), 0.984 (A1-costly), 0.969 (A2-shared), and
0.970 (A2 interaction). Each exceeded all 20 frozen-label permutation fits. Full
bootstrap, template leave-one-out, payoff-bin leave-one-out, and A/B mapping-split
stability left pools of 1, 10, 345, and 3 neurons respectively. Primary K=32 was
applied only where the stable pool exceeded 32.

### P4 stop

Discovery-train signed raw means were frozen before causal validation. Aggregate
natural replacements failed, followed by the one allowed causal-sign purification at
the frozen 60% state-sign and all-template-positive thresholds. Purification retained:

- A1 harm: 0/1;
- A1 costly: 1/10;
- A2 shared: 7/32;
- A2 stale interaction: 0/3.

The remaining A1-costly and A2-shared sets still failed real bidirectional replacement;
all bootstrap intervals included zero and/or the reverse direction had the wrong sign.
Accordingly P5-P9 are stopped, and final-confirmation outcomes remain unseen.

Final interpretation: `cett_v2/reports/final_decision.md`.
