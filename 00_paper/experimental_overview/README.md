# Experimental overview figure

From this directory with NumPy and Matplotlib installed, run

```sh
python3 make_experimental_overview.py
```

The script writes vector PDF and editable SVG, a 240-dpi PNG preview, and the manuscript asset `pics/experimental_overview.pdf`. No raster image, model quotation, inferred decision rule, or new experimental result is embedded.

## Provenance and exact meanings

**Panel A — common environment.** Nine blocks each have capacity 50, with 225 residents in total. Dark squares represent residents and pale squares represent unoccupied places. The shown initial populations are `[26,18,28,39,16,16,39,30,13]`. These are actual baseline initialization values, obtained from `yilin/LLM_Society_Data_Code_2026-11-20.zip`, member `LLM_Society_Data_Code/big_five_personality/sim/agent_initialization/citizens_var0.7.json`, and independently verified in the raw trajectory used for panel C. Capacity is a hard upper bound; the internal placement of resident squares is schematic. Every resident has the same utility function, `f(rho)=2*rho` for `rho<=0.5`, and `f(rho)=1.5-rho` for `rho>0.5`. The graph draws this exact function.

**Panel B — sequential choice.** The orange highlighted block is block 4 (one-based numbering) with 39 residents. The menu has **nine actions** in this city: stay or move to any of the other eight blocks, all of which have spare capacity. The table shows stay and two concrete moves, with a visible ellipsis marking the six other moves; destination blocks remain distinct actions even when their populations coincide. This is an **excerpt of available options**, not an observed LLM response. In the pictured initial state, moving to the 18-resident block (18→19) gives own-utility change `+0.04` and total-utility change `+1.52`; moving to the 13-resident block (13→14) gives own-utility change `−0.16` and total-utility change `+1.12`. These exact changes follow from the shared utility rule, including the change experienced by the residents remaining in the origin. The sign matrix classifies the four combinations of strictly positive or negative immediate changes in the mover’s utility and total utility. The two displayed moves illustrate win–win and altruistic sacrifice, respectively. The other categories in the matrix describe moves in the experiment generally. Staying changes neither quantity and is outside the matrix. The update box explicitly illustrates the altruistic option: the origin changes from 39 to 38 residents and the destination from 13 to 14. This hypothetical update is conditional on selecting that option; it is not an observed response. The panel illustrates the distinction between immediate own-utility and total-utility consequences; it does not assert which option a model selected. A choice updates the city before the next resident acts. Current populations/available moves and utility consequences, own history, recent decisions, and the optional public board are part of the experimental information design. The recent-history window is up to ten other recorded decisions; the exact prompt and board protocol are described in the manuscript.

**Panel C — outcomes.** The upper city is the **theoretical collective optimum**: `[25]*9`, at which total utility is 225. The lower city is **one observed inefficient endpoint**, not a typical outcome or a predicted consequence of either example action in B: `[28,28,28,29,28,28,28,28,0]`, with total utility 210.92. It is Claude-Opus-4.6, seed 42, no-board, `no_bbs_var0.7_none`, N=225, H=50. Source: `yilin/city_size_logs_2026-11-22.zip`, member `results/group/seed42/claude-opus-4-6/no_bbs_var0.7_none/step_log.json`. Its first state exactly matches the initial city in A; its endpoint is independently recorded in `big_five_personality/results/paper_metrics_mini.json` in the 20-Nov archive. The arrows and 'after repeated decisions' label indicate the collective consequences of repeated interactions, not a causal one-step branch from the two illustrative moves.

The city with an empty block illustrates how local choices and collective outcomes can diverge. It does not imply that empty blocks can never be refilled.

## Suggested caption

**Experimental setting: individual decisions and collective outcomes in an LLM society.** (A) The baseline city contains 225 residents in nine blocks, each with capacity 50. Dark squares represent residents and pale squares represent unoccupied places; the displayed populations are the baseline initialization. Residents share a utility function that peaks at half block capacity. (B) Residents act sequentially, choosing to stay or move to any non-full block. The nine-action menu comprises staying and moves to eight other blocks; two available moves from the highlighted block illustrate changes in the acting resident's utility, Δu, and in total utility, ΔU. The sign matrix classifies moves by whether each of those utilities rises or falls. The example update shows the origin and destination populations if the personally costly move is chosen. Each decision immediately updates the city before the next resident acts. Residents receive their own and recent decision histories; the message-board condition additionally permits public posts and endorsements. (C) Repeated decisions yield a city-level distribution. The even distribution is the theoretical collective optimum. The lower city is one observed inefficient endpoint from a no-board Claude-Opus-4.6 run, illustrating how residents can remain concentrated in fewer blocks. It is not the predicted outcome of either example move in B.

## Production

- Intended source size: 7.25 × 4.75 inches; manuscript width: 6.5 inches.
- Main labels: Arial, 8.5–12 pt at source size (minimum becomes ~7.62 pt at 6.5 inches).
- Vector square markers, paths, lines, and text only.
- SVG retains text objects; PDF embeds TrueType fonts.
- `qa_report.json` records numerical consistency and PDF resource checks.
