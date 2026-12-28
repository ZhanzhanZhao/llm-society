"""Rebuild the three trajectory panels in the supplementary public-advice figure."""
import csv
import runpy
import json
import os
from pathlib import Path
import random
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = Path(os.environ.get('FIGURE_OUTPUT', ROOT / 'reproduced'))
    out.mkdir(parents=True, exist_ok=True)
    prefix = 'Data/gsd1_experiment_runs/seed42/qwen3-8b/with_bbs_var0.7/'
    with ZipFile(ROOT.parent / '01_main_experiment/data/runs.zip') as archive:
        histories = [json.loads(archive.read(prefix + f'trajectories/R{i}.json'))['migration_history']
                     for i in range(225)]
        board = archive.read(prefix + 'message_boards.json').decode()
    assert 'Block 1 offers the highest increase in collective reward' in board
    states = []
    for turn in range(5):
        order = list(range(225))
        random.Random(42 + turn).shuffle(order)
        for i in order:
            move = histories[i][turn]
            options = move['context']['options_considered']
            pre = [options[str(q)]['population'] for q in range(9)]
            if states:
                assert pre == previous_post
            states.append(pre)
            previous_post = pre.copy()
            previous_post[int(move['from_block'])] -= 1
            previous_post[int(move['to_block'])] += 1
    assert len(states) == 1125 and states[-1][1] == 35 and states[-1][8] == 0
    with (out / 'herding_seed42_predecision_populations.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['decision_index', *(f'block_{q}' for q in range(9))])
        writer.writerows([i, *state] for i, state in enumerate(states))

    fig, ax = plt.subplots(figsize=(10, 4.4))
    for q in [0, 2, 3, 4, 5, 6, 7, 8, 1]:
        color = '#cd651d' if q == 1 else '#29304a' if q == 8 else '#b9bec2'
        label = f'Block {q}' if q in (1, 8) else 'Other blocks' if q == 0 else None
        ax.plot([state[q] / 50 for state in states], color=color, linewidth=1.1, label=label)
    ax.axhline(.5, linestyle='--', color='#555555', linewidth=.8)
    ax.set(xlabel='Successive decisions', ylabel='Block density', ylim=(0, 1),
           title='A   Following a public recommendation in the main experiment')
    ax.legend(frameon=False, ncol=3, loc='upper right')
    fig.savefig(out / "herding_seed42.pdf", bbox_inches="tight")
    plt.close(fig)

    # Panels B and C come from separate intervention runs, including a different seed-42 run.
    script = ROOT / "activation_behavior/fig_s6_three_seeds/reproduce.py"
    runpy.run_path(str(script))["reproduce"](out)


if __name__ == "__main__":
    main()
