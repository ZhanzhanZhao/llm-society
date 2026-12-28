"""Build the final four-model manual merge package from verified local endpoints."""
from pathlib import Path
from datetime import datetime, timezone
from html import escape
import copy
import difflib
import hashlib
import json
import re
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PACK = OUT / 'manual_overleaf'
PAPER = ROOT / 'The_Emergence_of_Altruism_in_LLM_Society_Journal/LLM_societies_Overleaf_2026-10-11/main_journal_new.tex'
EXPS = ROOT / 'qwen3_schelling_package/experiments'
VIS = ('all', 'neighborhood', 'own')
V_LABELS = ('Full', 'Neighborhood', 'Own block')
VARIANTS = ('original', 'paraphrase', 'reordered')
MODELS = ('Qwen3-8B', 'DeepSeek-Reasoner', 'Gemini 3.1 Flash-Lite (High)', 'o3-mini')
BLUE, ORANGE = '#287C9A', '#D2743C'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(name, value):
    (PACK / name).write_text(value, encoding='utf-8')

def write_json(name, value):
    write(name, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

def move_counts(cell):
    logs = read(cell / 'step_log.json')
    return [sum(a['density_before'] != a['density_after'] for a in step['actions']) for step in logs]

def completed_stop(row, cell=None):
    if cell is not None:
        counts = move_counts(cell)
        assert len(counts) == row['rounds'] and sum(counts) == row['moves']
        row['round_moves'] = counts
        row['stopping_criterion_met'] = len(counts) >= 3 and all(n <= 22 for n in counts[-3:])
    else:
        # Every original Qwen / DeepSeek endpoint stopped before the maximum.
        assert row['rounds'] < 12
        row['stopping_criterion_met'] = True
    row['capped_without_stopping_criterion'] = not row['stopping_criterion_met']
    if row['capped_without_stopping_criterion']:
        assert row['rounds'] == 12

def load_data():
    base = read(OUT / 'results.json')
    assert read(OUT / 'combined_verification.json')['status'] == 'passed'
    cross = {(r['model'], r['visibility'], r['board']): copy.deepcopy(r) for r in base['cross_model_rows']}
    sources = [{'path': str((OUT / 'results.json').relative_to(ROOT)), 'sha256': sha(OUT / 'results.json')},
               {'path': str((OUT / 'combined_verification.json').relative_to(ROOT)), 'sha256': sha(OUT / 'combined_verification.json')}]
    for row in cross.values():
        assert row['status'] == 'verified'
        completed_stop(row)
    for batch, model in [('gemini31_flashlite_visibility_20261023', MODELS[2]), ('o3mini_visibility_20261024', MODELS[3])]:
        folder = EXPS / batch
        audit = read(folder / 'integration_verified.json')
        assert audit['status'] == 'passed' and audit['report_sha256'] == sha(folder / 'report.json')
        assert read(folder / 'results/verification.json')['status'] == 'passed'
        report = read(folder / 'report.json')
        assert report['verified'] == 6 and len(report['rows']) == 6
        sources.append({'path': str((folder / 'report.json').relative_to(ROOT)), 'sha256': sha(folder / 'report.json')})
        for r in report['rows']:
            row = copy.deepcopy(r)
            assert row['model'] == model and row['status'] == 'verified'
            completed_stop(row, folder / 'results' / row['path'])
            cross[model, row['visibility'], row['board']] = row
    prompt = {(r['variant'], r['visibility'], r['board']): copy.deepcopy(r) for r in base['prompt_rows']}
    for (variant, vis, board), row in prompt.items():
        assert row['status'] == 'completed'
        if row['rounds'] < 12:
            completed_stop(row)
        elif variant == 'paraphrase':
            cell = EXPS / 'prompt_robustness_20261021/results/paraphrase/seed42/qwen3-8b/with_bbs_var0.7_none_visneighborhood'
            completed_stop(row, cell)
        else:
            cell = EXPS / 'failed_cells_repair_20261022/results/qwen/seed42/qwen3-8b/with_bbs_var0.7_none_visneighborhood'
            completed_stop(row, cell)
    assert len(cross) == 24 and len(prompt) == 18
    assert all(prompt[p, 'own', b]['eta'] < prompt[p, 'all', b]['eta'] for p in VARIANTS for b in (False, True))
    assert all(prompt[p, 'own', True]['eta'] < prompt[p, 'own', False]['eta'] for p in VARIANTS)
    return base, cross, prompt, sources

def value(row, metric):
    return row['eta'] if metric == 'eta' else row['ec'][metric]['excess_pp']

def save_figure(fig, name):
    for ext in ('pdf', 'png', 'svg'):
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

def figures(cross, prompt):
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

def fig_tex(filename, caption, label):
    return '\n'.join([r'\begin{figure}[htbp]', r'\centering', r'\includegraphics[width=\linewidth]{' + filename + '.pdf}',
                      r'\caption{' + caption + '}', r'\label{' + label + '}', r'\end{figure}', ''])

def snippets(cross, prompt):
    effects = {(m, v): {k: value(cross[m, v, True], k) - value(cross[m, v, False], k)
                        for k in ('eta', 'altruistic', 'egoistic')} for m in MODELS for v in VIS}
    # Outline: a concise main finding; design and contrasts in the supplement; completed prompt sensitivity.
    main = (r'\textcolor{green}{Matched optional-board comparisons across four models showed that communication depended on both visibility and model identity '
            r'(Fig.~\ref{fig:chichen_visibility_board}; Table~\ref{tab:chichen_visibility_board}). '
            'With full visibility, the board raised welfare to the optimum for DeepSeek-Reasoner and Gemini 3.1 Flash-Lite (High), '
            'while Qwen3-8B and o3-mini reached the same welfare with and without the board. '
            'With own-block visibility, board access lowered endpoint welfare from $0.8754$ to $0.7227$ for Flash-Lite and from $0.8750$ to $0.5799$ for o3-mini. '
            'DeepSeek-Reasoner instead improved from $0.7806$ to $1.0000$. '
            'Restricted observation can therefore accompany a reversal of the benefit of communication, although this pattern was model-dependent. '
            'Across the original Qwen3-8B prompt and two variants, own-block welfare remained below full-visibility welfare in all six prompt-by-board comparisons, '
            r'while the magnitude and board effect varied (Fig.~\ref{fig:chichen_prompt_robustness}).}' + '\n')

    methods = (r'\subsection{Matched visibility and optional-board comparisons}' + '\n'
               r'\label{sec:chichen_matched_visibility}' + '\n'
               'We crossed three visibility levels with board absence or presence for Qwen3-8B, DeepSeek-Reasoner, Gemini 3.1 Flash-Lite (High), and o3-mini. '
               'The 24 conditions shared one initial city (initialization variance 0.7), 225 residents, nine blocks of capacity 50, GSD~1, and decision-order seed 42. '
               r'Visibility and payoff-card restrictions followed section~\ref{sec:visibility_protocol}, but the board allowed optional recommendations, posting, and liking, rather than mandatory density reports. '
               r'Runs stopped after three consecutive rounds with at least 90\% of residents staying, or after 12 rounds. '
               'Reported outcomes are single-initialization endpoints. The two own-block Flash-Lite runs and the own-block board-off o3-mini run reached the cap without meeting the stopping criterion.\n\n'
               'Qwen3-8B used temperature zero, thinking disabled, and a 4,096-token output limit. '
               'The other models used 32,768-token output limits without a specified temperature. DeepSeek-Reasoner used native reasoning, Flash-Lite used high thinking, and o3-mini used the provider-default reasoning setting. '
               r'The DMX responses identified the latter two models as \texttt{gemini-3.1-flash-lite} and \texttt{o3-mini-2025-01-31}. '
               'The Flash-Lite runs are separate from the archived Gemini-2.5-Pro experiments. '
               r'All endpoints passed trajectory replay. Welfare is $\eta=U/U^{\mathrm{optimal}}$; excess choice (EC) uses the opportunity-conditioned baseline and filters in section~\ref{sec:measurement_detail}. '
               r'Costly helping requires $\Delta u<0,\Delta U>0$, and egoistic gain requires $\Delta u>0,\Delta U<0$.' + '\n\n')

    result = ('With full visibility, board access raised welfare from $0.9374$ to $1.0000$ for DeepSeek-Reasoner and from $0.8571$ to $1.0000$ for Flash-Lite '
              r'(Fig.~\ref{fig:chichen_visibility_board}; Table~\ref{tab:chichen_visibility_board}). '
              f'Their costly-helping biases increased by {effects[MODELS[1], "all"]["altruistic"]:.1f} and {effects[MODELS[2], "all"]["altruistic"]:.1f} percentage points, '
              f'while egoistic-gain biases decreased by {-effects[MODELS[1], "all"]["egoistic"]:.1f} and {-effects[MODELS[2], "all"]["egoistic"]:.1f} points, respectively. '
              'Qwen3-8B reached optimal welfare in both full-visibility conditions, although both choice biases increased with the board; o3-mini welfare remained $0.9374$.\n\n'
              'Under neighborhood visibility, board effects on welfare were small for Qwen3-8B, DeepSeek-Reasoner, and Flash-Lite, whereas o3-mini declined from $0.9360$ to $0.8571$. '
              'Under own-block visibility, Flash-Lite and o3-mini declined from $0.8754$ to $0.7227$ and from $0.8750$ to $0.5799$, respectively. '
              f'Their egoistic-gain EC values became less negative by {effects[MODELS[2], "own"]["egoistic"]:.1f} and {effects[MODELS[3], "own"]["egoistic"]:.1f} points; '
              f'o3-mini costly-helping EC also fell by {-effects[MODELS[3], "own"]["altruistic"]:.1f} points. '
              'These egoistic-gain biases remained below the uniform-menu baseline. '
              'DeepSeek-Reasoner instead improved from $0.7806$ to $1.0000$, whereas Qwen3-8B changed little ($0.7829$ versus $0.7785$). '
              'Thus, restricted observation altered the welfare and behavioral effects of communication, without producing a uniform response across models.\n')

    cap = (r'\textbf{Optional-board outcomes across visibility levels.} Columns show the four models; rows show endpoint welfare $\eta$, costly-helping EC, and egoistic-gain EC. '
           'EC is measured in percentage points relative to the opportunity-conditioned uniform-menu baseline (zero). '
           'Blue squares indicate board absence and orange circles board presence. Full, Neighbor, and Own denote full, neighborhood, and own-block visibility. '
           'Daggers in the welfare panels mark 12-round endpoints that did not meet the stopping criterion; all other runs met it. '
           'Each condition uses the same initial city and seed 42. Lines connect categories as a visual guide.')
    rows = []
    for mi, model in enumerate(MODELS):
        if mi: rows.append(r'\addlinespace[3pt]')
        for vis, label in zip(VIS, V_LABELS):
            off, on = (cross[model, vis, b] for b in (False, True))
            def eta_cell(r):
                return f'{r["eta"]:.4f}' + (r'$^{\dagger}$' if r['capped_without_stopping_criterion'] else '')
            name = model if vis == 'all' else ''
            if name == MODELS[2]: name = r'\shortstack[l]{Gemini 3.1 Flash-Lite\\(High)}'
            rows.append(' & '.join([name, label, eta_cell(off), eta_cell(on), f'{effects[model, vis]["altruistic"]:+.1f}', f'{effects[model, vis]["egoistic"]:+.1f}']) + r' \\')
    table = '\n'.join([r'\begin{table}[htbp]', r'\ManuscriptTableSetup', r'\centering', r'\setlength{\tabcolsep}{4pt}',
                       r'\caption{\textbf{Matched optional-board contrasts.} Welfare is $\eta$. $\Delta EC_H$ and $\Delta EC_E$ are board-on minus board-off costly-helping and egoistic-gain biases, in percentage points. Daggers mark endpoints at the 12-round cap without meeting the stopping criterion; the associated EC contrasts include those runs.}',
                       r'\label{tab:chichen_visibility_board}', r'\begin{tabular}{@{}llrrrr@{}}', r'\toprule',
                       r'Model & Visibility & $\eta_{\rm off}$ & $\eta_{\rm on}$ & $\Delta EC_H$ & $\Delta EC_E$ \\', r'\midrule',
                       *rows, r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])
    supplement = (r'\begingroup' + '\n' + r'\color{green}' + '\n' + methods + result + '\n' +
                  fig_tex('chichen_visibility_board', cap, 'fig:chichen_visibility_board') + '\n' + table + r'\endgroup' + '\n')

    own = [prompt[v, 'own', True]['eta'] for v in VARIANTS]
    prompt_result = (r'\paragraph{Results.} All 12 new prompt-variant runs and six reused original-prompt runs were completed. '
                     'Own-block welfare was below full-visibility welfare in all six prompt-by-board comparisons '
                     r'(Fig.~\ref{fig:chichen_prompt_robustness}). With the board present, own-block welfare was '
                     rf'$\eta={own[0]:.4f}$ under the original prompt, ${own[1]:.4f}$ after equivalent rewording, and ${own[2]:.4f}$ after reordering. '
                     'In each prompt version, own-block welfare was also lower with the board than without it. '
                     r'Under neighborhood visibility, reordering yielded $\eta=0.8576$ with the board versus $0.9356$ without it. '
                     'Thus, the full-to-own-block welfare decline was consistent across these prompt changes, whereas its magnitude and the board effect were sensitive to wording and instruction order.\n')
    pcap = (r'\textbf{Prompt sensitivity of Qwen3-8B welfare.} Original, equivalently reworded, and reordered prompts were compared under the same visibility and optional-board conditions. '
            r'Points show endpoint welfare $\eta$ for one initial city and seed 42, using the same scale in all panels. '
            'Blue squares indicate board absence and orange circles board presence. Daggers identify the reworded and reordered neighborhood board-on runs, '
            'which reached 12 rounds without meeting the stopping criterion. Lines connect categories as a visual guide.')
    prompt_add = prompt_result + fig_tex('chichen_prompt_robustness', pcap, 'fig:chichen_prompt_robustness')
    return [('01_main_results.tex', main), ('02_matched_visibility.tex', supplement), ('03_prompt_results.tex', prompt_add)], effects

def html_page(parts, audit, cross, prefix):
    def href(name): return prefix + name
    def code(i):
        name, content = parts[i - 1]
        return f'<details><summary>展开英文 LaTeX，复制第 {i} 处</summary><div class="tools"><button onclick="copyCode({i},this)">复制整段</button><a href="{href(name)}" download>下载这段</a></div><pre id="code{i}">{escape(content)}</pre></details>'
    table = ''
    for model in MODELS:
        cells = ''.join(f'<td>{cross[model,v,False]["eta"]:.4f} → {cross[model,v,True]["eta"]:.4f}</td>' for v in VIS)
        table += f'<tr><th>{escape(model)}</th>{cells}</tr>'
    ziplink = '../overleaf_minimal.zip' if not prefix else 'overleaf_minimal.zip'
    return r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chichen · 论文手工修改清单</title><style>
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#243845;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1040px;margin:auto;padding:32px 28px 60px}h1{font-size:30px;line-height:1.3;margin:8px 0 14px}h2{font-size:20px;margin:0 0 12px}h3{font-size:16px;margin:16px 0 6px}p{margin:8px 0 14px}a{color:#176b8e;text-underline-offset:3px}.muted,small{color:#647782}.eyebrow{font-size:12px;letter-spacing:1px;color:#587381}section{background:#fff;border:1px solid #dce5e9;border-radius:12px;padding:22px 24px;margin:18px 0}.stats{display:flex;gap:10px;flex-wrap:wrap}.stats span{padding:8px 13px;background:#e9f1f4;border-radius:6px}.actions{display:flex;gap:12px;flex-wrap:wrap}.actions a{padding:9px 14px;background:#1f6f8e;color:white;border-radius:6px;text-decoration:none}.anchor{padding:10px 12px;background:#f2f5f7;border-left:3px solid #2c7892;overflow-wrap:anywhere;font:13px/1.6 ui-monospace,Consolas,monospace}.step{color:#29778f;margin-right:10px}.note{font-size:13px;color:#667984}table{width:100%;border-collapse:collapse;font-size:13px;white-space:nowrap}th,td{text-align:left;padding:9px 10px;border-bottom:1px solid #e6ecef}thead{background:#f1f6f8}.tablewrap{overflow:auto}.fig{width:100%;display:block;margin:12px auto 0}.smallfig{max-width:900px}details{margin-top:15px;border-top:1px solid #e5ecef;padding-top:10px}summary{cursor:pointer;font-weight:600;color:#236a85}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:520px;overflow:auto;background:#f7f9fa;padding:14px;font:12px/1.65 Consolas,monospace}.tools{display:flex;align-items:center;gap:15px;margin:12px 0}button{background:#206f8a;color:white;border:0;border-radius:5px;padding:8px 16px;cursor:pointer}.result{border-left:3px solid #d79a5b;padding-left:12px}.checklist li{margin:9px 0}footer{font-size:12px;color:#71818b}@media(max-width:600px){main{padding:16px}section{padding:16px}h1{font-size:25px}}
</style><body><main>
<div class="eyebrow">CHICHEN · 更新至 2026-10-24 · 四模型实验已完成</div>
<h1 id="overview">改 3 处文字，上传 2 张图</h1>
<p>代码已经写好。按下面的搜索位置复制到 Overleaf；新增的表格包含在第 2 段里。若已粘贴过旧版，替换对应整段，避免重复。</p>
''' + f'''<div class="actions"><a href="{ziplink}" download>下载完整修改包</a><a href="{href('additions_preview.pdf')}">查看新增内容 PDF</a></div>
<section><h2>你的工作与结果</h2><div class="stats"><span><b>24 组</b> 视野 × 留言板</span><span><b>12 组</b> 新增提示词实验</span><span><b>3 组</b> 强制报告复现</span></div>
<p class="note">四模型各跑 3 档视野 × 有无留言板。提示词另复用 Qwen 原版 6 组，去重后共 39 组完整轨迹；不同留言板协议分开分析。</p>
<p class="result"><b>主结论：</b>留言板的效果依赖视野与模型。全视野下 DeepSeek、Flash-Lite 受益；只看本区时 Flash-Lite、o3-mini 福利降低，DeepSeek 仍受益。提示词改写后，Qwen 的“本区福利低于全视野”方向始终一致，但幅度变化。</p>
<div class="tablewrap"><table><thead><tr><th>模型</th><th>全视野：无 → 有</th><th>邻域：无 → 有</th><th>本区：无 → 有</th></tr></thead><tbody>{table}</tbody></table></div>
<p class="note">表内为终点福利 η。Flash-Lite 本区两组与 o3-mini 本区无板组停于 12 轮上限，图表已标记。新跑的 Gemini 是 3.1 Flash-Lite（High）；旧 2.5 Pro 数据继续保留在原历史表中。</p></section>
<section id="step1"><h2><span class="step">01</span>正文 Results：增加一段</h2>
<p>搜索下句，在<b>所在整段结束后</b>、紧随其后的 <code>\\FloatBarrier</code> 之前插入（原稿约第 {audit['anchor_lines'][0]} 行）。</p>
<div class="anchor">A separate ten-round \\texttt{{Qwen3-8B}} visibility rerun</div>
<p>这段概括四模型的共同趋势、DeepSeek 的差异，以及提示词敏感性。若已插入以 <code>Matched optional-board comparisons</code> 开头的旧段，直接替换该段。</p>{code(1)}</section>
<section id="step2"><h2><span class="step">02</span>补充材料：增加跨模型消融小节</h2>
<p>搜索下面这行，在其后、<code>Prompt-robustness protocol</code> 小节之前插入（原稿约第 {audit['anchor_lines'][1]} 行）。</p>
<div class="anchor">% Source: source_data/qwen3_visibility_20261021.json</div>
<p>新增内容：实验设置、结果分析、1 张四模型图、1 张 12 行结果表。若已有 <code>\\label{{sec:chichen_matched_visibility}}</code>，替换该小节对应的整个 <code>\\begingroup … \\endgroup</code> 块。</p>
<a href="{href('chichen_visibility_board.pdf')}"><img class="fig" alt="四个模型在三档视野下的福利、利他与利己选择偏好" src="{href('chichen_visibility_board.png')}"></a>
<p class="note">每列一个模型，每行一个指标。蓝色无板，橙色有板；福利和 EC 分开呈现。EC 为相对基线的选择偏差，单位百分点。</p>{code(2)}</section>
<section id="step3"><h2><span class="step">03</span>提示词小节：补上结果</h2>
<p>在 <code>Prompt-robustness protocol</code> 内找到下面的注释，替换这一整行；前面的三段方法和后面的 <code>\\endgroup</code> 保留（原稿约第 {audit['anchor_lines'][2]} 行）。</p>
<div class="anchor">% Chichen: results pending.</div>
<p>若已插过旧版，替换此小节的 <code>\\paragraph{{Results.}}</code> 及紧随的提示词图。结果写为“6/6 个对比方向一致，降幅和留言板效应对提示词敏感”。</p>
<a href="{href('chichen_prompt_robustness.pdf')}"><img class="fig smallfig" alt="原版、改写和重排提示词的福利比较" src="{href('chichen_prompt_robustness.png')}"></a>{code(3)}</section>
<section><h2>最后上传这 2 个文件</h2><ul class="checklist">
<li><a href="{href('chichen_visibility_board.pdf')}" download>chichen_visibility_board.pdf</a>：上传到 <code>main_journal_new.tex</code> 同级；已有同名图就覆盖。</li>
<li><a href="{href('chichen_prompt_robustness.pdf')}" download>chichen_prompt_robustness.pdf</a>：同上。图号、表号由 LaTeX 自动生成。</li></ul>
<p class="note">不用上传完整论文。可顺手删除约第 169 行那条“robustness results are pending”注释，它不影响排版。新增代码沿用绿色修订标记，原有历史实验表保持原样。</p></section>
<footer>24 组跨模型数据与 18 组提示词数据均来自已核验端点。原始正文文件未被覆盖。<a href="{href('merge_audit.json')}">查看核对记录</a></footer>
</main><script>
async function copyCode(i,b){{const text=document.getElementById('code'+i).textContent;try{{await navigator.clipboard.writeText(text);b.textContent='已复制'}}catch(e){{const t=document.createElement('textarea');t.value=text;document.body.append(t);t.select();const ok=document.execCommand('copy');t.remove();b.textContent=ok?'已复制':'请选中代码手工复制'}}}}
</script></body></html>'''

def main():
    PACK.mkdir(exist_ok=True)
    # Keep the previous manual package available without modifying experiment records.
    backup = OUT / 'manual_overleaf_before_four_models.zip'
    if not backup.exists():
        with zipfile.ZipFile(backup, 'w', zipfile.ZIP_DEFLATED) as z:
            for path in PACK.iterdir():
                if path.is_file(): z.write(path, path.name)
    base, cross, prompt, sources = load_data()
    figures(cross, prompt)
    parts, effects = snippets(cross, prompt)
    for name, content in parts:
        assert not any(ord(c) < 32 and c != '\n' for c in content), name
        write(name, content)
    original = PAPER.read_text(encoding='utf-8')
    a1 = next(l for l in original.splitlines() if l.startswith(r'\textcolor{green}{A separate ten-round'))
    a2 = '% Source: source_data/qwen3_visibility_20261021.json'
    a3 = '% Chichen: results pending. Report all completed variants, including reversals, after numerical trajectory verification; do not infer robustness from this protocol description alone.'
    assert all(original.count(a) == 1 for a in (a1, a2, a3))
    merged = original.replace(a1, a1 + '\n\n' + parts[0][1].rstrip()).replace(a2, a2 + '\n\n' + parts[1][1].rstrip()).replace(a3, parts[2][1].rstrip())
    for label in ('sec:chichen_matched_visibility', 'fig:chichen_visibility_board', 'tab:chichen_visibility_board', 'fig:chichen_prompt_robustness'):
        assert merged.count(r'\label{' + label + '}') == 1
    diff = ''.join(difflib.unified_diff(original.splitlines(True), merged.splitlines(True), fromfile='current/main_journal_new.tex', tofile='manual_merge/main_journal_new.tex'))
    write('minimal_changes.diff', diff)
    write('merged_for_review.tex', merged)
    audit = dict(status='passed', updated_at=datetime.now(timezone.utc).isoformat(), interim=False,
                 data_sha256=sha(OUT / 'results.json'), manuscript_sha256=sha(PAPER), source_manuscript_modified=False,
                 manual_edit_locations=3, figure_count=2, table_count=1, matched_conditions=24,
                 prompt_conditions=18, new_prompt_conditions=12, reused_original_conditions=6,
                 unique_societies_including_mandatory_rerun=39,
                 matched_decisions=sum(r['decisions'] for r in cross.values()),
                 anchor_lines=[original[:original.index(a)].count('\n') + 1 for a in (a1, a2, a3)],
                 sources=sources, added_lines=sum(l.startswith('+') and not l.startswith('+++') for l in diff.splitlines()),
                 removed_lines=sum(l.startswith('-') and not l.startswith('---') for l in diff.splitlines()),
                 outline=['Main Results: visibility-dependent communication effects with model differences; prompt direction.',
                          'Supplement: matched design and inference settings; full-visibility effects; restricted-visibility effects; figure and table.',
                          'Prompt subsection: completed results, direction and magnitude; compact welfare figure.'],
                 paragraph_roles=['Main synthesis', 'Supplement design', 'Inference and measurement', 'Full-visibility outcomes', 'Restricted-visibility outcomes', 'Prompt sensitivity'],
                 claim_evidence={'board_effects': [{'model': m, 'visibility': v, **e} for (m, v), e in effects.items()],
                                 'own_lower_than_full_prompt_comparisons': 6, 'own_board_lower_prompt_comparisons': 3,
                                 'capped_cross_model': [{'model': m, 'visibility': v, 'board': b, 'last_three_round_moves': r['round_moves'][-3:]}
                                                     for (m, v, b), r in cross.items() if r['capped_without_stopping_criterion']]},
                 self_review={'contribution': 'Four-model matched visibility-by-board comparison plus Qwen prompt sensitivity.',
                              'clarity': 'Three exact merge anchors; one 12-panel figure and one 3-panel figure; welfare and EC distinguished.',
                              'strength': 'Descriptive paired single-initialization contrasts; no significance or universal-benefit claim.',
                              'completeness': 'All 24 matched endpoints and all 18 prompt endpoints; stopped-at-cap status shown.',
                              'method': 'Model names and reasoning settings retained; historical Gemini 2.5 Pro and mandatory boards kept separate.'})
    write_json('merge_audit.json', audit)
    write_json('plot_data.json', {'cross_model': list(cross.values()), 'prompt': list(prompt.values()), 'sources': sources})
    # Same text and figures as the merge snippets, with only external-reference display text resolved for standalone reading.
    preview = '\n'.join([r'\documentclass[10pt]{article}', r'\usepackage[letterpaper,margin=18mm]{geometry}',
                         r'\usepackage{graphicx,booktabs,xcolor,amsmath,float}',
                         r'\newcommand{\ManuscriptTableSetup}{\small\linespread{1}\selectfont}',
                         r'\renewcommand{\textcolor}[2]{#2}\renewcommand{\color}[1]{}',
                         r'\usepackage[hidelinks]{hyperref}', r'\setlength{\parskip}{5pt}', r'\setlength{\parindent}{0pt}',
                         r'\begin{document}', r'\section*{1. Addition to the main Results}', parts[0][1],
                         r'\section*{2. Supplementary addition}', parts[1][1].replace('[htbp]', '[H]'),
                         r'\clearpage\section*{3. Addition to the prompt-robustness subsection}', parts[2][1].replace('[htbp]', '[H]'), r'\end{document}'])
    preview = preview.replace(r'section~\ref{sec:visibility_protocol}', 'the existing visibility protocol').replace(r'section~\ref{sec:measurement_detail}', 'the existing measurement section')
    write('additions_preview.tex', preview)
    (OUT / 'paper_revision.html').write_text(html_page(parts, audit, cross, 'manual_overleaf/'), encoding='utf-8')
    write('index.html', html_page(parts, audit, cross, ''))
    print(json.dumps({k: audit[k] for k in ('status', 'matched_conditions', 'matched_decisions', 'prompt_conditions', 'manual_edit_locations', 'anchor_lines')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
