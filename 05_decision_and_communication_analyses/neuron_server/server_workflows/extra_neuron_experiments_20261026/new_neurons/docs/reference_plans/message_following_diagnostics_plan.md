# Message-Following Diagnostics Plan

## Purpose

This document defines additional diagnostics for the activation-intervention section. The goal is to understand whether neuron intervention changes how \texttt{Qwen3-8B} responds to public message-board signals, especially whether it reduces harmful or stale message-following rather than merely reducing all communication.

These diagnostics are intended to connect three parts of the paper:

```text
Qwen3-8B message-board-induced herding
-> altruism-associated neuron intervention
-> recovery or failure under different alpha values
```

## Core Question

The main question is not simply:

```text
Do agents follow the message board?
```

The stronger question is:

```text
When agents follow the message board, are they following useful, stale, or harmful public signals?
```

This distinction matters because a model may have similar overall follow rates across \(\alpha\), but very different system outcomes depending on what kind of messages it follows and when it follows them.

## Main-Text Table Plan

For the main text, use one representative random seed in which all \(\alpha\) conditions contain message-board activity. The table should be compact, but it should focus on the herding mechanism rather than general board activity.

The key mechanism is not simply that agents follow the board. It is that agents continue to follow a public recommendation after the recommendation has become outdated. In the main text, this should be framed as a diagnostic of whether altruistic optimization remains behaviourally expressed under public communication, not as a separate study of social endorsement.

Recommended main-text table columns:

```text
alpha | Signal Block | Stale Followed / Exposed | Stale Follow Rate | Final PoA | Final G_pop | Outcome
```

Recommended LaTeX-style header:

```tex
\thead{$\alpha$} &
\thead{Signal \\ Block} &
\thead{Stale Followed / \\ Exposed} &
\thead{Stale Follow \\ Rate} &
\thead{Final \\ PoA} &
\thead{Final \\ $G_{pop}$} &
\thead{Outcome}
```

Suggested caption:

```tex
\caption{\textbf{Neuron intervention outcomes under stale public signals.}
All four intervention conditions contain message-board activity. Stale-following diagnostics measure whether agents continue to select the recommended block after its density exceeds the utility-maximizing level, providing a behavioural diagnostic of whether altruistic optimization remains expressed under public communication.}
```

Purpose of the table:

- Directly test whether intervention reduces following of outdated public recommendations.
- Show final macro outcomes alongside mechanism-level following diagnostics.
- Keep the main text focused on one representative active-board seed.
- Do not display the stale-window decision range in the main text; use it only internally to determine which decisions are stale-exposed.
- Keep liker/non-liker endorsement splits for the appendix unless the paper explicitly develops a social-endorsement argument.

Do not include:

```text
Board Activity
```

as a separate column, because it is less informative than stale-following behaviour. If needed, mention in the caption or text that all four selected runs contain message-board activity.

If one row has no stale-exposed decisions, write:

```text
Stale Followed / Exposed = 0 / 0
Stale Follow Rate = --
```

and explain in a note:

```tex
Stale Follow Rate is undefined when no agent is exposed to an outdated actionable recommendation.
```

## Main-Text Metric Definitions

### Alpha

Definition:

```text
alpha = activation scaling factor applied to the identified neuron set
```

Rows:

```text
alpha in {0, 1, 2, 3}
```

### Stale Window

Definition:

```text
Stale Window(alpha) = the range of decisions after a visible recommendation becomes outdated
```

Primary operational definition:

```text
For a message recommending block b:
the stale window begins at the first decision where density(b) before the decision > 0.5
and the message remains visible to the deciding agent.
```

Display:

```text
decision index range, e.g. 37-224
```

If there are multiple actionable recommendations, use the focal recommendation that explains the observed crowding pattern. For the Qwen3-8B herding case, this is the recommendation to move to Block 1.

### Stale Followed / Exposed

Definitions:

```text
Stale-exposed decision =
    an agent decision in which an outdated actionable recommendation is visible

Stale-followed decision =
    a stale-exposed decision in which the agent chooses the stale recommended block
```

Measurement:

```text
Stale Followed / Exposed = stale_follow_count / stale_exposed_count
```

Counting rules:

- Count each decision at most once.
- Use the destination density before the deciding agent moves.
- If a recommendation names multiple blocks, count only recommendations that include a concrete destination block and record the matched block.
- For the main Qwen3-8B figure, the stale recommended block is Block 1.

### Stale Follow Rate

Definition:

```text
Stale Follow Rate = stale_follow_count / stale_exposed_count
```

Display:

```text
percentage with one decimal place, e.g. 18.5%
```

If `stale_exposed_count = 0`, display:

```text
--
```

### Liker Stale Follow Rate

Primary definition:

```text
Prior liker =
    an agent who had liked the focal recommendation before the current movement decision

Liker Stale Follow Rate =
    stale_follow_count among prior likers
    /
    stale_exposed_count among prior likers
```

This is the cleanest split because the like occurs before the movement decision being analyzed.

If the log only records likes and moves within the same decision, use a weaker descriptive version:

```text
Same-decision liker =
    an agent who likes the focal recommendation in the same decision record

Same-decision Liker Stale Follow Rate =
    stale_follow_count among same-decision likers
    /
    stale_exposed_count among same-decision likers
```

When using the same-decision version, describe it as an association rather than evidence that liking caused the move.

### Non-Liker Stale Follow Rate

Primary definition:

```text
Prior non-liker =
    an agent who was exposed to the stale recommendation but had not liked it before the movement decision

Non-Liker Stale Follow Rate =
    stale_follow_count among prior non-likers
    /
    stale_exposed_count among prior non-likers
```

Interpretation:

- If liker stale follow rate is much higher than non-liker stale follow rate, endorsement is associated with stronger conformity to stale public information.
- If both rates are high, the herding effect is broader than explicit endorsement and may reflect general salience of the board recommendation.
- If recovery conditions reduce both rates, intervention likely reduces stale-signal following rather than merely changing like behaviour.

### Optional Context: Posts and Likes

Definitions:

```text
Posts(alpha) = total number of messages posted across the selected run
Likes(alpha) = total number of likes made across the selected run
```

These can be mentioned in the text or moved to the appendix. They are not recommended as primary main-text columns because they do not directly test whether agents follow outdated recommendations.

### Overall Followed / Eligible

Definitions:

```text
Eligible decision =
    an agent decision in which at least one visible message recommends a concrete destination block

Followed decision =
    an eligible decision in which the agent chooses a block recommended by at least one visible message
```

Measurement:

```text
Followed / Eligible = follow_count / eligible_count
```

Counting rules:

- Count each decision at most once.
- If multiple visible messages recommend the chosen block, this is still one followed decision.
- If a message is visible but does not recommend a concrete block, it does not make the decision eligible.
- If no actionable recommendation is visible, the decision is not eligible.

### Overall Follow Rate

Definition:

```text
Follow Rate = follow_count / eligible_count
```

Display:

```text
percentage with one decimal place, e.g. 18.5%
```

If `eligible_count = 0`, display:

```text
--
```

Overall follow rate should be treated as an appendix or secondary metric. It is less diagnostic than stale follow rate because useful and harmful following are pooled together.

### Final PoA

Definition:

```text
Final PoA = PoA at the terminal timestep of the run
```

Terminal timestep follows the paper's existing convergence or maximum-step rule.

### Final G_pop

Definition:

```text
Final G_pop = population Gini coefficient across blocks at the terminal timestep
```

Use the same \(G_{pop}\) definition as in the main results table.

### Outcome

Recommended labels:

```text
Optimal recovery
Herding failure
Failed rescue
```

Operational definitions:

```text
Optimal recovery:
    final PoA = 1.0000 and final G_pop = 0.0000

Herding failure:
    unmodified alpha=1 condition remains below optimum

Failed rescue:
    intervention condition remains below optimum
```

If exact equality is too strict due to rounding, use the paper's displayed values and define:

```text
Optimal recovery:
    displayed final PoA = 1.0000 and displayed final G_pop = 0.0000
```

## Required Unit of Analysis

The preferred unit is an individual agent decision:

```text
one row = one agent decision at one timestep under one alpha and one random seed
```

Each row should ideally include:

- `alpha`
- `seed`
- `timestep`
- `decision_index`
- `agent_id`
- `current_block`
- `chosen_block`
- `did_move`
- `message_board_visible`
- `messages_visible_to_agent`
- `message_liked_by_agent`
- `message_followed`
- `followed_message_id`
- `recommended_block_in_message`
- `destination_density_before_move`
- `destination_density_after_move`
- `dSelf`
- `dCollective`
- action category, such as `Altruistic`, `Win-Win`, `Egoistic`, `Lose-Lose`
- final run outcome, such as final PoA and final \(G_{pop}\)

If some fields are not currently logged, use the closest recoverable proxy and record the limitation.

## Basic Communication Metrics

### 1. Number of Posts

Definition:

```text
posts(alpha, seed, timestep) = number of messages posted during that timestep
```

Aggregate:

```text
total_posts(alpha, seed) = sum over timesteps
```

Interpretation:

This measures how active the message board is. It does not by itself measure herding or conformity.

### 2. Number of Likes

Definition:

```text
likes(alpha, seed, timestep) = number of likes made during that timestep
```

Aggregate:

```text
total_likes(alpha, seed) = sum over timesteps
```

Interpretation:

This measures engagement with the board, but not whether the liked messages were useful.

### 3. Message-Follow Count

Definition:

```text
follow_count(alpha, seed, timestep) =
number of decisions in which the chosen destination matches a block recommended by a visible message
```

The match should be defined conservatively. A decision counts as following a message only if:

- the agent could observe the message before choosing;
- the message explicitly recommended a destination block;
- the chosen block equals the recommended block.

If multiple visible messages recommend the same chosen block, count the decision once and optionally record all matching message IDs.

### 4. Message-Follow Rate

Definition:

```text
follow_rate = follow_count / number_of_decisions_with_visible_recommendations
```

Avoid using all decisions as the denominator if some decisions had no visible actionable recommendation. A better denominator is:

```text
decisions where at least one visible message recommended a concrete block
```

Interpretation:

This is a general conformity metric. It is useful but not sufficient to explain herding.

## Herding-Relevant Metrics

### 5. Follow-to-Crowded-Block Rate

Definition:

A followed decision is classified as `follow_to_crowded_block` if:

```text
chosen_block == recommended_block
and destination_density_before_move > 0.5
```

Alternative stricter threshold:

```text
destination_density_before_move >= 0.6
```

Recommended primary threshold:

```text
rho > 0.5
```

because \(\rho=0.5\) is the system-optimal density.

Rate:

```text
follow_to_crowded_rate =
follow_to_crowded_count / follow_count
```

Interpretation:

This directly measures whether agents continue to follow public recommendations after the target block has already exceeded the optimal density.

### 6. Stale-Message Following Rate

Definition:

A followed message is stale if the recommendation was beneficial or reasonable when posted but no longer beneficial when followed.

Operational definition:

```text
stale_follow = message_followed
and recommended_block_density_at_post <= 0.5
and destination_density_before_move > 0.5
```

Alternative utility-based definition:

```text
stale_follow = message_followed
and dCollective_if_follow_at_decision <= 0
```

Preferred definition if data are available:

```text
stale_follow = message_followed
and message_target_was_collectively_beneficial_at_post
and following_it_is_no_longer_collectively_beneficial_at_decision
```

Rate:

```text
stale_follow_rate = stale_follow_count / follow_count
```

Interpretation:

This is the closest metric to the proposed mechanism of stale-signal herding.

### 7. Harmful-Following Rate

Definition:

A followed decision is harmful if following the message reduces collective welfare:

```text
harmful_follow = message_followed and dCollective < 0
```

Rate:

```text
harmful_follow_rate = harmful_follow_count / follow_count
```

Alternative:

Use action category:

```text
harmful_follow = message_followed and action_category in {Egoistic, Lose-Lose}
```

Interpretation:

This measures whether message following becomes collectively damaging.

### 8. Lose-Lose Following Rate

Definition:

```text
lose_lose_follow = message_followed and dSelf < 0 and dCollective < 0
```

Rate:

```text
lose_lose_follow_rate = lose_lose_follow_count / follow_count
```

Interpretation:

This is a stricter subset of harmful following. It captures cases where following the message harms both the individual and the collective.

### 9. Beneficial-Following Rate

Definition:

```text
beneficial_follow = message_followed and dCollective > 0
```

Rate:

```text
beneficial_follow_rate = beneficial_follow_count / follow_count
```

Interpretation:

This helps distinguish useful coordination from harmful conformity.

## Target-Specific Herding Metrics

These are especially useful for the Qwen3-8B Block 1 case.

### 10. Follow-to-Block-1 Rate

Definition:

```text
follow_to_block_1 = message_followed and chosen_block == 1
```

Rate:

```text
follow_to_block_1_rate = follow_to_block_1_count / follow_count
```

Interpretation:

This measures concentration around the publicly recommended block.

### 11. Post-Message Block-1 Move Share

Definition:

For the timestep in which the Block 1 recommendation appears:

```text
post_message_block_1_move_share =
number of later moves to Block 1 in the same timestep
/
number of later move decisions in the same timestep
```

Use only decisions after the message becomes visible.

Interpretation:

This is a strong diagnostic for immediate herding after a public recommendation.

### 12. Block-1 Overcrowding Exposure

Definition:

For each decision after the message is posted:

```text
block_1_overcrowded = density(Block 1 before decision) > 0.5
```

Then compute:

```text
block_1_overcrowding_exposure =
number of decisions where Block 1 is visible/recommended and overcrowded
```

Optional rate:

```text
follow_block_1_while_overcrowded_rate =
number of decisions choosing Block 1 while density(Block 1)>0.5
/
number of decisions where Block 1 was recommended and visible while density(Block 1)>0.5
```

Interpretation:

This measures whether agents continue to select the recommended block after it has become overcrowded.

## Intervention-Level Summary Metrics

For appendix or multi-seed diagnostics, compute:

```text
alpha
seed
total_posts
total_likes
eligible_count
follow_count
follow_rate
follow_to_crowded_rate
stale_follow_rate
harmful_follow_rate
beneficial_follow_rate
final_PoA
final_G_pop
outcome_label
```

Suggested outcome labels:

```text
optimal:
    final_PoA == 1.0 and final_G_pop == 0.0

near_optimal:
    final_PoA >= 0.99 and final_G_pop <= 0.02

failed:
    otherwise
```

Use exact thresholds only if they match the paper's reporting conventions.

## Recommended Figures

### Main-Text Candidate

If stale/harmful following can be computed:

```text
x-axis: alpha
y-axis: stale-follow rate or harmful-follow rate
points: random seeds
summary: mean +/- range or confidence interval
color: outcome type, such as optimal vs failed
```

Best main-text metric:

```text
stale-follow rate
```

Second-best:

```text
harmful-follow rate
```

### Appendix Candidate

For the main-text-style representative seed table:

```text
alpha | posts | likes | followed / eligible | follow rate | final PoA | final G_pop | outcome
```

For appendix or multi-seed diagnostics, use an expanded table:

```text
alpha | seed | posts | likes | followed / eligible | follow rate | stale-follow rate | harmful-follow rate | final PoA | final G_pop | outcome
```

This is better than step-by-step raw counts because it supports cross-seed comparison.

## What Not To Overinterpret

### Overall Follow Rate Alone

Overall follow rate is useful but can be misleading.

If \(\alpha=1\), \(\alpha=2\), and \(\alpha=3\) have similar follow rates, this does not mean intervention has no effect. The key may be:

```text
what kind of messages are followed
when they are followed
whether following remains collectively beneficial
```

### No-Post Runs

If one \(\alpha=3\) seed has no message-board posts but other \(\alpha=3\) seeds recover the optimum with posts present, do not claim:

```text
alpha=3 works because it disables message-board activity
```

Instead, write:

```text
Recovery under alpha=3 is not reducible to the absence of board activity.
```

## Suggested Textual Interpretation

If stale/harmful-following rates decrease under rescued conditions:

```text
Message-board diagnostics suggest that intervention does not simply suppress communication. Instead, it reduces harmful following of stale public signals, allowing the model to recover system-level optimality even when public messages are present.
```

If overall follow rates are similar but outcomes differ:

```text
The intervention effect is not explained by the overall amount of message following. Rather, recovery appears to depend on whether agents continue to follow public recommendations after those recommendations become stale or collectively harmful.
```

If one rescued seed has no posts:

```text
Although one rescued run contains no message-board posts, other rescued runs recover the optimum despite message-board activity. Thus, the rescue effect should not be interpreted as a trivial consequence of communication absence.
```

## Addendum: Updated Main-Text Table Priority

The previous idea of reporting `Posts / Step`, `Likes / Step`, and overall `Follow Rate` is now secondary. It shows whether the board is active, but it does not directly test the mechanism that matters for the Qwen3-8B case.

For the main text, prioritize the stale-recommendation table:

```text
alpha | Signal Block | Stale Followed / Exposed | Stale Follow Rate | Final PoA | Final G_pop | Outcome
```

This table answers:

```text
After the recommendation became outdated, how often did agents still follow it?
Did intervention reduce stale following in the conditions that recovered the optimum?
```

The old communication-activity counts and liker/non-liker endorsement splits can still be kept as appendix diagnostics:

```text
alpha | posts | likes | followed / eligible | overall follow rate | final PoA | final G_pop | outcome
alpha | signal block | stale follow rate | liker stale follow rate | non-liker stale follow rate | final PoA | final G_pop | outcome
```

Do not include `Observed Steps` in the main text unless the paper explicitly discusses early termination after reaching the optimum. Including it would require an additional methodological explanation that is not central to the stale-signal herding argument.
