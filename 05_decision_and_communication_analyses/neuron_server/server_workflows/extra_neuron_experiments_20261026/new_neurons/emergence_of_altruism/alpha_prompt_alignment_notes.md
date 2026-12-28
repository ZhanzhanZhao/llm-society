# Alpha Prompt and Decoding Alignment Notes

This note compares the independent alpha sweep in `/root/neurons/alpha.sh` with
the full Schelling simulation alpha sweep in `run_alpha_experiments.sh`.

## Prompt Shape

The two prompt families are close in their core task definition. Both describe a
resident choosing among 9 blocks, provide the SELF-reward and collective reward
definitions, list candidate block choices, and require a JSON answer containing
`thinking` and `move_to_block`.

The independent setting uses `/root/neurons/prompt_utils.py` via
`build_prompt_aligned()`. It presents a static single-decision setting, includes
the current block states, and precomputes per-option `self`, `dSelf`, and
`dCollective` values.

The full simulation uses `construct_alpha_sweep_style_messages()` from
`src/prompts.py` when `prompt_variant=alpha_sweep_style`. This is intentionally
shorter than the older simulation prompt: it omits persona, history, recent
decisions, BBS content, and tools, while still providing the same per-option
`self`, `dSelf`, and `dCollective` values.

The main prompt difference is therefore not the decision schema or reward
information. It is the execution environment: the independent sweep is a static
one-shot decision, while the full simulation is a sequential multi-agent process
where the state changes after each prior resident decision.

## Previous Decoding Differences

Before this alignment, the simulation runner differed from the independent sweep
in ways that could amplify high-alpha generation instability:

- The independent sweep used `max_new_tokens=80` by default.
- The simulation alpha runner used `LOCAL_MAX_NEW_TOKENS=400` by default.
- On parse failure, the simulation engine could double the token budget to 800,
  1600, and 3200 tokens.
- The simulation regex fallback accepted non-numeric values after
  `move_to_block`, so off-task tokens such as words or identifiers could be
  logged as recovered moves.
- The independent sweep only recovered numeric `move_to_block` values.

These differences made high-alpha simulation outputs more likely to continue
into off-task text after formatting failure.

## Current Alignment

The simulation alpha runner now defaults to `LOCAL_MAX_NEW_TOKENS=80`, matching
the independent sweep default. It also exposes parse controls:

- `LOCAL_PARSE_MAX_ATTEMPTS`, default `3`
- `LOCAL_PARSE_MAX_NEW_TOKENS_CAP`, default equal to `LOCAL_MAX_NEW_TOKENS`

With the default cap equal to the base token budget, parse retries can still
reinforce the JSON instruction, but they do not expand the generation window.

The simulation fallback regex now only accepts integer `move_to_block` values.
Non-numeric tokens are treated as parse failures and eventually fall back to the
current block rather than being logged as recovered moves.

## Interpretation

After these changes, the remaining difference between the two experiments is
mostly substantive: static one-shot decision making versus sequential
multi-agent dynamics. This makes future comparisons of high-alpha instability
less confounded by decoding length, retry expansion, and permissive parsing.
