"""复现论文中的两张图；只读取本地数据，不调用模型 API。

安装依赖：python -m pip install matplotlib
画全部图：python plot_figures.py
只画图 1：python plot_figures.py --figure visibility
只画图 2：python plot_figures.py --figure prompt
默认导出 PDF、PNG、SVG 到 figures/。可用 --formats png 仅导出 PNG。
"""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ===== 清单 1：数据路径、模型顺序、颜色 =====
HERE = Path(__file__).resolve().parent
PACK = HERE / 'figures'
FORMATS = ('pdf', 'png', 'svg')
VIS = ('all', 'neighborhood', 'own')
VARIANTS = ('original', 'paraphrase', 'reordered')
MODELS = ('Qwen3-8B', 'DeepSeek-Reasoner', 'Gemini 3.1 Flash-Lite (High)', 'o3-mini')
BLUE, ORANGE = '#287C9A', '#D2743C'

# ===== 清单 2：共用样式、图例、导出 =====
def value(row, metric):
    return row['eta'] if metric == 'eta' else row['ec'][metric]['excess_pp']

def save_figure(fig, name):
    for ext in FORMATS:
        fig.savefig(PACK / f'{name}.{ext}', bbox_inches='tight', pad_inches=.04, dpi=250, facecolor='white')
    plt.close(fig)

def style(ax):
    ax.set_xlim(-.12, 2.12)
    ax.set_xticks(range(3), ('Full', 'Neighbor', 'Own'))
    ax.tick_params(length=2.5, pad=3, labelsize=7, colors='#3E4C55')
    ax.grid(axis='y', color='#E6EBEE', lw=.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('bottom', 'left'):
        ax.spines[side].set_color('#9DABB1')
        ax.spines[side].set_linewidth(.55)

def series(ax, rows, metric, board, cap_marks=True):
    color = ORANGE if board else BLUE
    ys = [value(row, metric) for row in rows]
    ax.plot(range(3), ys, 'o-' if board else 's--', color=color, ms=4.1, lw=1.3,
            mfc=color if board else 'white', mec=color, mew=.9, zorder=3 if board else 4)
    if cap_marks:
        for x, (y, row) in enumerate(zip(ys, rows)):
            if row['capped_without_stopping_criterion']:
                ax.annotate('†', (x, y), xytext=(4, 3), textcoords='offset points', color=color, fontsize=9)

def legend(fig, capped=True):
    handles = [Line2D([], [], color=BLUE, marker='s', ls='--', ms=4, mfc='white', lw=1.3, label='Board off'),
               Line2D([], [], color=ORANGE, marker='o', ms=4, lw=1.3, label='Board on')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.44 if capped else .52, -.004),
               ncol=2, frameon=False, fontsize=8, columnspacing=2)
    if capped:
        fig.text(.74, .016, '† 12-round cap', fontsize=7.5, color='#52646E', va='center')

# ===== 清单 3：图 1，四模型 × 三档视野 × 有无留言板 =====
def plot_visibility_board(cross):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 4.8))
    fig.subplots_adjust(left=.09, right=.988, top=.885, bottom=.105, hspace=.27, wspace=.22)
    titles = ('Qwen3-8B', 'DeepSeek-Reasoner', 'Gemini 3.1 Flash-Lite\n(High)', 'o3-mini')
    for ci, model in enumerate(MODELS):
        axes[0, ci].set_title(titles[ci], fontsize=8.2, fontweight='bold', color='#203E4D', pad=13)
        for ri, metric in enumerate(('eta', 'altruistic', 'egoistic')):
            ax = axes[ri, ci]
            style(ax)
            if metric == 'eta':
                ax.set_ylim(.50, 1.055); ax.set_yticks((.5, .75, 1.0))
            elif metric == 'altruistic':
                ax.set_ylim(-46, 49); ax.set_yticks((-40, 0, 40)); ax.axhline(0, color='#9CABB2', lw=.8)
            else:
                ax.set_ylim(-78, 4); ax.set_yticks((-70, -35, 0)); ax.axhline(0, color='#9CABB2', lw=.8)
            ax.text(.0, 1.035, chr(97 + ri * 4 + ci), transform=ax.transAxes, fontsize=8.2, fontweight='bold', color='#344A56')
            if ri < 2: ax.tick_params(labelbottom=False)
            if ci: ax.tick_params(labelleft=False)
            for board in (False, True):
                series(ax, [cross[model, v, board] for v in VIS], metric, board, cap_marks=metric == 'eta')
        axes[0, 0].set_ylabel(r'Welfare $\eta$', fontsize=8)
        axes[1, 0].set_ylabel('Costly helping\nEC (pp)', fontsize=8)
        axes[2, 0].set_ylabel('Egoistic gain\nEC (pp)', fontsize=8)
    legend(fig)
    save_figure(fig, 'chichen_visibility_board')



# ===== 清单 4：图 2，Qwen 提示词鲁棒性 =====
def plot_prompt_robustness(prompt):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.15))
    fig.subplots_adjust(left=.075, right=.988, top=.82, bottom=.24, wspace=.24)
    for i, (variant, title) in enumerate(zip(VARIANTS, ('Original', 'Equivalent rewording', 'Reordered instructions'))):
        ax = axes[i]; style(ax)
        ax.set_ylim(.47, 1.055); ax.set_yticks((.5, .75, 1))
        ax.set_title(title, fontsize=8.4, color='#203E4D', pad=9)
        ax.text(.0, 1.035, chr(97 + i), transform=ax.transAxes, fontweight='bold', fontsize=8)
        if i: ax.tick_params(labelleft=False)
        for board in (False, True):
            rows = [prompt[variant, v, board] for v in VIS]
            series(ax, rows, 'eta', board)
            y = rows[-1]['eta']
            ax.annotate(f'{y:.3f}', (2, y), xytext=(-3, -13 if board and y > .6 else 7), textcoords='offset points',
                        ha='right', color=ORANGE if board else BLUE, fontsize=7,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.95, pad=.3))
    axes[0].set_ylabel(r'Welfare $\eta$', fontsize=8)
    legend(fig)
    save_figure(fig, 'chichen_prompt_robustness')

# ===== 清单 5：运行入口；仅读取已核验的 plot_data.json =====
def main():
    global PACK, FORMATS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', choices=('all', 'visibility', 'prompt'), default='all')
    parser.add_argument('--data', type=Path, default=HERE / 'plot_data.json')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'figures')
    parser.add_argument('--formats', nargs='+', choices=('pdf', 'png', 'svg'), default=['pdf', 'png', 'svg'])
    args = parser.parse_args()
    PACK, FORMATS = args.output_dir, args.formats
    PACK.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.data.read_text(encoding='utf-8'))
    cross = {(r['model'], r['visibility'], r['board']): r for r in data['cross_model']}
    prompt = {(r['variant'], r['visibility'], r['board']): r for r in data['prompt']}
    assert len(cross) == 24 and len(prompt) == 18
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none'})
    if args.figure in ('all', 'visibility'):
        plot_visibility_board(cross)
    if args.figure in ('all', 'prompt'):
        plot_prompt_robustness(prompt)
    print('Figures saved to:', PACK.resolve())

if __name__ == '__main__':
    main()
