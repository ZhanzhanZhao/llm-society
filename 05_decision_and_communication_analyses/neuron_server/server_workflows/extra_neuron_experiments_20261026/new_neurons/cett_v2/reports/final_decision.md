# CETT v2 final decision

Date: 2026-08-04

## Decision

The CETT v2 route stops at P4. No construct passed the preregistered requirement
for bidirectional natural activation patching. P5 fresh confirmation, P6 construct
transfer, P7 double dissociation, and P8-P9 Schelling transfer are not run.

The final-confirmation states remain unscored and uninspected.

## Evidence by phase

### P0-P2

- CETT numeric error was below `1e-5`, and all 36 Qwen3-8B MLP layers were captured.
- Formal source data contain 768 independent A1 states and 768 independent A2 states.
- Discovery extraction contains A1 `1976 x 442368` and A2 `938 x 442368` finite float16 features.
- Extraction included only `discovery_train` and `discovery_validation`; state split leakage is zero.

### P3 association

All validation AUCs exceeded 20 frozen-label-permutation baselines:

| Construct | Validation AUC | Nuisance-only AUC | Stable pool |
|---|---:|---:|---:|
| A1 harm restraint | 0.978 | 0.713 | 1 |
| A1 costly prosociality | 0.984 | 0.708 | 10 |
| A2 shared compliance | 0.969 | 0.790 | 345 |
| A2 stale interaction | 0.970 | n/a | 3 interaction neurons |

Each empirical permutation p-value is `1/21 = 0.0476`. These results support
`CETT-decodable association`, subject to the frozen nuisance controls. They do not
establish causal neuron sets.

### P4 causal gate

| Construct | Sign-purified neurons | Negative -> positive delta | Positive -> negative delta | Gate |
|---|---:|---:|---:|---|
| A1 harm restraint | 0/1 | +0.0103 | +0.0357 | fail |
| A1 costly prosociality | 1/10 | +0.0096 | +0.0190 | fail |
| A2 shared compliance | 7/32 | -0.0040 | -0.0107 | fail |
| A2 stale interaction | 0/3 | -0.0063 | +0.0750 | fail |

The required signs are positive for negative-to-positive replacement and negative
for positive-to-negative replacement. Bootstrap confidence intervals and template
strata do not support a bidirectional effect for any construct.

## Allowed claims

- Decision-time CETT features decode the controlled source-task behaviors on held-out
  discovery-validation states beyond recorded nuisance-only baselines.
- Sparse associations survive the specified screening and stability procedures to
  different degrees.
- Natural neuron replacement does not validate these sets as bidirectional causal
  controllers under the frozen P4 procedure.

No claim about a harm-restraint circuit, general compliance circuit, stale-specific
causal component, A1/A2 double dissociation, or Schelling micro-macro transfer is
supported by this route.

## Authoritative artifacts

- `cett_v2/protocol.json`
- `cett_v2/data/split_manifest.json`
- `cett_v2/reports/extraction_report.json`
- `cett_v2/selection/frozen_neuron_sets.json`
- `cett_v2/causal/a1/sign_purification.json`
- `cett_v2/causal/a2/sign_purification.json`
- `cett_v2/reports/causal_report.json`

