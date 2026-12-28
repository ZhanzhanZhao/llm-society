# Message-Following Diagnostics

- Data root: `/workspace/emergence_of_altruism/Experiments_20260706_045304_prompt_calc/Qwen/Qwen3-8B`
- Representative scenario: `with_bbs_var0.7`
- Random seed: `512`
- Focal signal: first actionable POST per run (Signal Block column)

## Main-text table (stale-following)

| alpha | Signal Block | Stale Window | Stale Followed / Exposed | Stale Follow Rate | Liker Stale Follow Rate | Non-Liker Stale Follow Rate | Final PoA | Final G_pop | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 9--449 | 45 / 441 | 10.2% | 12.3% | 9.0% | 1.0000 | 0.0000 | Optimal recovery |
| 1 | 1 | 9--1124 | 239 / 1116 | 21.4% | 22.0% | 19.2% | 0.8823 | 0.2035 | Herding failure |
| 2 | 1 | 9--1124 | 168 / 1116 | 15.1% | 14.9% | 15.6% | 0.9108 | 0.1165 | Failed rescue |
| 3 | 2 | 23--224 | 24 / 202 | 11.9% | -- | 11.9% | 1.0000 | 0.0000 | Optimal recovery |

Notes:
- Signal Block = block recommended by the first public post in decision order.
- Stale Window = decision-index range where that recommendation is visible and density(Signal Block) >= 0.5 before the move.
- Stale Follow Rate = stale followed / stale exposed (pooled, not per-step mean).
- Liker Stale Follow Rate uses **prior** likers only (liked focal message in an earlier decision).
- Stale Follow Rate is `--` when no stale-exposed decisions exist.
- Outcome: Optimal recovery = PoA 1.0000 & G_pop 0.0000; Herding failure = unmodified α=1 below optimum; Failed rescue = intervention α below optimum.

## Appendix-style table (all analyzed scenarios)

| scenario | alpha | seed | Stale Window | Stale Followed / Exposed | Stale Follow Rate | Liker Stale | Non-Liker Stale | Posts | Likes | Follow Rate | Final PoA | Final G_pop | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| with_bbs_var0.7 | 0 | 512 | 9--449 | 45 / 441 | 10.2% | 12.3% | 9.0% | 1 | 297 | 11.4% | 1.0000 | 0.0000 | Optimal recovery |
| with_bbs_var0.7 | 1 | 512 | 9--1124 | 239 / 1116 | 21.4% | 22.0% | 19.2% | 2 | 1099 | 22.2% | 0.8823 | 0.2035 | Herding failure |
| with_bbs_var0.7 | 2 | 512 | 9--1124 | 168 / 1116 | 15.1% | 14.9% | 15.6% | 1 | 787 | 15.6% | 0.9108 | 0.1165 | Failed rescue |
| with_bbs_var0.7 | 3 | 512 | 23--224 | 24 / 202 | 11.9% | -- | 11.9% | 2 | 79 | 19.8% | 1.0000 | 0.0000 | Optimal recovery |
| with_bbs_varrandom | 0 | 512 | 4--1124 | 171 / 1121 | 15.3% | 14.7% | 16.7% | 1 | 768 | 15.3% | 0.9124 | 0.1343 | Failed rescue |
| with_bbs_varrandom | 1 | 512 | 12--1124 | 239 / 1113 | 21.5% | 21.4% | 21.6% | 4 | 1075 | 25.5% | 0.8932 | 0.1965 | Herding failure |
| with_bbs_varrandom | 2 | 512 | 5--1124 | 206 / 1120 | 18.4% | 18.6% | 18.0% | 6 | 784 | 27.3% | 0.8571 | 0.2252 | Failed rescue |
| with_bbs_varrandom | 3 | 512 | 107--224 | 18 / 118 | 15.3% | -- | 15.3% | 1 | 68 | 15.3% | 1.0000 | 0.0000 | Optimal recovery |

## LaTeX (main-text)

```tex
\begin{table}[t]
\centering
\caption{\textbf{Intervention outcomes and stale-recommendation following in a representative active-board seed.} All four intervention conditions contain message-board activity. The focal public signal is the first posted actionable recommendation in each run (Signal Block). Stale-following diagnostics measure whether agents continue to select that recommended block after its density exceeds the utility-maximizing level. Liker and non-liker rates split exposed decisions by prior endorsement of the focal signal.}
\label{tab:message_following_intervention}
\begin{tabular}{cccccccccc}
\toprule
\thead{$\alpha$} & \thead{Signal \\ Block} & \thead{Stale \\ Window} & \thead{Stale Followed / \\ Exposed} & \thead{Stale Follow \\ Rate} & \thead{Liker Stale \\ Follow Rate} & \thead{Non-Liker Stale \\ Follow Rate} & \thead{Final \\ PoA} & \thead{Final \\ $G_{pop}$} & \thead{Outcome} \\
\midrule
0 & 1 & 9--449 & 45 / 441 & 10.2% & 12.3% & 9.0% & 1.0000 & 0.0000 & Optimal recovery \\
1 & 1 & 9--1124 & 239 / 1116 & 21.4% & 22.0% & 19.2% & 0.8823 & 0.2035 & Herding failure \\
2 & 1 & 9--1124 & 168 / 1116 & 15.1% & 14.9% & 15.6% & 0.9108 & 0.1165 & Failed rescue \\
3 & 2 & 23--224 & 24 / 202 & 11.9% & -- & 11.9% & 1.0000 & 0.0000 & Optimal recovery \\
\bottomrule
\end{tabular}
\end{table}
```
