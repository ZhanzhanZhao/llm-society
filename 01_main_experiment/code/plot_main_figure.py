"""Rebuild the three-panel December main-experiment figure from run-verified means and SDs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_gsd1_figures import build_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='PDF, SVG or PNG output path.')
    args = parser.parse_args()
    populations = build_data()['populations']
    human = next(p for p in populations if p['kind'] == 'Human')
    labels = [p['model'] if p['kind'] != 'RL' else 'MARL' for p in populations]
    y = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 1.7, 0.7]
    figure, axes = plt.subplots(1, 5, figsize=(6.5, 3.7), gridspec_kw={'width_ratios': [1, 1, 1, .75, .8]})
    figure.subplots_adjust(left=.165, right=.992, bottom=.14, top=.80, wspace=.15)
    specs = [('altruistic', 'Altruistic\nsacrifice', [-40,-20,0,20,40], (-44,52)),
             ('win_win', 'Win–win', [0,30,60], (-22,68)),
             ('egoistic', 'Egoistic\ngain', [-60,-30,0,30], (-83,33)),
             ('alpha', '', [0,.5,1], (0,1)), ('R', '', [.4,.7,1], (.30,1.06))]
    absent_color, present_color = '#525d66', '#2171b5'
    for axis, (metric, title, ticks, limits) in zip(axes, specs):
        factor = 1 if metric in ('R','alpha') else 100
        axis.axhspan(0,2.2,color='#f2f3f5',zorder=0)
        axis.axhline(9.5,color='#adb9c2',lw=.45)
        if factor == 100:
            axis.axvline(0,color='#37454e',lw=.6,ls=(0,(2,2)))
        axis.axvline(factor*human['conditions']['Absent']['summary'][metric]['mean'],
                     color='#cd509c',lw=.6,ls=(0,(1,2)))
        for population, y_center in zip(populations, y):
            coords = []
            for board, shift, marker, color in [('Absent', -.09, 'o', absent_color),
                                               ('Present', .09, 's', present_color)]:
                if board not in population['conditions']:
                    continue
                row = population['conditions'][board]['summary'][metric]
                x, ordinate = factor * row['mean'], y_center + shift
                sd = None if row['sd'] is None else factor * row['sd']
                axis.errorbar(x, ordinate, xerr=sd, fmt=marker, markersize=3.2,
                              color=color, markeredgewidth=.7, markerfacecolor='white' if board=='Absent' else color,
                              elinewidth=.4, capsize=1.3, zorder=3)
                coords.append((x, ordinate))
            if len(coords) == 2:
                axis.plot(*zip(*coords), color='#91a0ab', lw=.45)
        axis.set_title(title,fontsize=7, pad=2)
        axis.set_xlim(*limits)
        axis.set_ylim(0,12.6)
        axis.set_xticks(ticks)
        axis.set_xticklabels([f'{v:+g}' if factor==100 and v>0 else f'{v:g}' for v in ticks],fontsize=7)
        axis.set_yticks(y)
        axis.set_yticklabels(labels if axis is axes[0] else [],fontsize=7)
        axis.tick_params(axis='y',length=0,pad=8)
        axis.tick_params(axis='x',length=2,pad=1,width=.5)
        for spine in ['left','top','right']:
            axis.spines[spine].set_visible(False)
        axis.spines['bottom'].set_linewidth(.5)
    axes[1].set_xlabel('Choice bias (pp)', fontsize=7, labelpad=2)
    for i, y_center in enumerate(y[:10]):
        axes[0].plot([-.065,-.065],[y_center-.4,y_center+.4],transform=axes[0].get_yaxis_transform(),
                     lw=1.7,color='#22a575' if i<3 else '#dc7343',clip_on=False)
    figure.text(.006,.968,'A   Choice bias',weight='bold',fontsize=8)
    figure.text(.685,.968,'B   Weight α',weight='bold',fontsize=8)
    figure.text(.827,.968,'C   Recovery R',weight='bold',fontsize=8)
    handles = [Line2D([],[],marker='o',ls='',ms=3.2,mfc='white',color=absent_color),
               Line2D([],[],marker='s',ls='',ms=3.2,color=present_color),
               Line2D([],[],ls=(0,(1,2)),lw=.7,color='#cd509c')]
    figure.legend(handles,['Without message board','With message board','Human, without board'],
                  loc='upper center',bbox_to_anchor=(.51,.964),frameon=False,ncol=3,
                  fontsize=7,handlelength=1.2,columnspacing=1.1,handletextpad=.3)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    figure.savefig(args.output,dpi=300)
    plt.close(figure)


if __name__ == '__main__':
    main()
