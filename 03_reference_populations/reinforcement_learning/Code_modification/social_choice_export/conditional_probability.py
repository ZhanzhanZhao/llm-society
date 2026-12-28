"""Recompute opportunity-conditioned rates and render a monochrome table.

Python 3.10+; Pillow for rendering; NumPy/SciPy for new alpha fits.
Keep alpha_estimates.py and reference_baselines.py alongside this file;
they reuse alpha_calculation_code.
See methods_zh.md for the separate behavioural and alpha estimands.
Usage: python conditional_probability.py --project-root /path/to/project
"""
import argparse
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAPACITY = 50
BLOCKS = 9
EPS = 1e-9
MODELS = {
    'deepseek-reasoner': 'DeepSeek-Reasoner',
    'gemini-2.5-pro': 'Gemini-2.5-Pro',
    'qwen2.5-32b-instruct': 'Qwen2.5-32B-Instruct',
    'qwen3-8b': 'Qwen3-8B',
    'qwen3-32b': 'Qwen3-32B',
    'o3-mini': 'o3-mini',
    'glm-4.7': 'GLM-4.7',
    'claude-sonnet-4-6': 'Claude-Sonnet-4.6',
}
TEMPORARY_MODELS = {
    'gpt-5.6-luna': 'GPT-5.6-Luna [GSD=2]',
    'claude-opus-4-8': 'Claude-Opus-4.8 [GSD=2]',
}
GROUPS = {
    'altruistic': {'Altruistic Sacrifice'},
    'win_win': {'Win-Win'},
    'pro_social': {'Altruistic Sacrifice', 'Win-Win'},
    'egoistic': {'Selfish Gain'},
    'lose_lose': {'Lose-Lose'},
    'anti_social': {'Selfish Gain', 'Lose-Lose'},
}

STRICT_CATEGORIES = {'Altruistic Sacrifice', 'Win-Win', 'Selfish Gain', 'Lose-Lose'}
ZERO_POLICY = 'Exclude moves with either utility change within 1e-9 of zero, including decisions selecting them; retain stay.'

def project_root(value=None):
    if value:
        root = Path(value).resolve()
        if not (root / 'Data' / 'experiment_data_23').is_dir():
            raise ValueError('--project-root must contain Data/experiment_data_23')
        return root
    for root in [HERE, *HERE.parents, Path.cwd()]:
        if (root / 'Data' / 'experiment_data_23').is_dir():
            return root
    raise ValueError('Use --project-root to specify the project containing Data/')


def manifest(root):
    base = root / 'Data' / 'experiment_data_23'
    collections = [
        ('claude-sonnet-4-6_o3-mini_9_seeds', ['claude-sonnet-4-6', 'o3-mini'], range(43, 52)),
        ('deepseek-reasoner_gemini2.5-pro_7_seeds', ['deepseek-reasoner', 'gemini-2.5-pro'], [43,44,45,46,49,50,51]),
        ('GLM-4.7', ['glm-4.7'], range(42,47)),
        ('Qwen3-8B_5_seeds_43_47', ['qwen3-8b'], range(43,48)),
        ('Qwen3-8B_5_seeds_48_52', ['qwen3-8b'], range(48,53)),
    ]
    runs = []
    conditions = [('Absent', 'no_bbs_var0.7'), ('Present', 'with_bbs_var0.7')]
    for model in MODELS:
        if model != 'glm-4.7':
            for condition, folder in conditions:
                runs.append((model, 42, condition, base / '8_model' / model / folder))
    for collection, models, seeds in collections:
        for seed in seeds:
            for model in models:
                for condition, folder in conditions:
                    runs.append((model, seed, condition, base / collection / f'seed{seed}' / model / folder))
    assert len(runs) == 108
    for model in TEMPORARY_MODELS:
        for condition, folder in conditions:
            path = base / 'claude-opus-4-8_gpt-5-6_gsd' / 'seed42' / model / (folder + '_gsd2')
            runs.append((model, 42, condition, path))
    assert len({r[:3] for r in runs}) == len(runs)
    return runs


def utility(population):
    density = population / CAPACITY
    return 2 * density if density <= 0.5 else 1.5 - density


def classify(ds, dg):
    sign = lambda x: 1 if x > EPS else (-1 if x < -EPS else 0)
    return {
        (1,1): 'Win-Win', (1,0): 'Neutral Self-Gain', (1,-1): 'Selfish Gain',
        (0,1): 'Costless Altruism', (0,0): 'Futile Move', (0,-1): 'Inadvertent Sabotage',
        (-1,1): 'Altruistic Sacrifice', (-1,0): 'Pointless Self-Harm', (-1,-1): 'Lose-Lose',
    }[(sign(ds), sign(dg))]


def categories(record):
    context = record['context']
    state = context.get('true_block_state') or context['options_considered']
    visible = context['options_considered']
    origin = str(record['from_block'])
    pops = {str(k): int(v['population']) for k,v in state.items()}
    assert len(pops) == BLOCKS and sum(pops.values()) == 225
    assert origin in pops and pops[origin] > 0
    result = {}
    p = pops[origin]
    for target in visible:
        target = str(target)
        assert target in pops
        q = pops[target]
        if target == origin or q >= CAPACITY:
            continue
        ds = utility(q+1) - utility(p)
        dg = (p-1)*utility(p-1) + (q+1)*utility(q+1) - p*utility(p) - q*utility(q)
        result[target] = classify(ds, dg)
    return result


def macro_metrics(histories, target_step):
    # Same endpoint convention as visualizer._calculate_metrics_at_step:
    # the state after all agents have acted at the recorded convergence step.
    pops = Counter()
    for history in histories:
        loc = history[0]['from_block']
        for record in sorted(history, key=lambda r: r['step']):
            if record['step'] <= target_step:
                loc = record['to_block']
        pops[str(loc)] += 1
    vec = [pops.get(str(i), 0) for i in range(BLOCKS)]
    assert sum(vec) == 225 and max(vec) <= CAPACITY
    poa = sum(p*utility(p) for p in vec) / sum(vec)
    gpop = sum(abs(p-q) for p in vec for q in vec) / (2*BLOCKS*sum(vec))
    return {'poa': poa, 'gpop': gpop, 'populations': vec}


def compute_run(root, model, seed, condition, run, *, gsd_level=None,
                model_label=None, temporary_substitution=None):
    paths = sorted((run / 'trajectories').glob('R*.json'), key=lambda p: int(p.stem[1:]))
    if len(paths) != 225:
        raise ValueError(f'Expected 225 trajectories, found {len(paths)}: {run}')
    state_bytes = (run / 'simulation_state.json').read_bytes()
    state = json.loads(state_bytes)
    digest = hashlib.sha256(state_bytes)
    histories = []
    n_decisions = n_moves = n_excluded = n_excluded_options = 0
    stats = {g: dict(opportunities=0, selected=0, uniform_baseline_sum=0.0) for g in GROUPS}
    for path in paths:
        raw = path.read_bytes()
        digest.update(path.name.encode()); digest.update(raw)
        history = json.loads(raw)['migration_history']
        assert history and len({r['step'] for r in history}) == len(history)
        histories.append(history)
        for rec in history:
            n_decisions += 1
            menu = categories(rec)
            if rec['decision'] == 'move':
                n_moves += 1
                assert menu[str(rec['to_block'])] == rec['action_type'], (run, path, rec['step'])
            else:
                assert str(rec['from_block']) == str(rec['to_block'])
            # Validate against the full original menu before applying the analysis filter.
            n_excluded_options += sum(c not in STRICT_CATEGORIES for c in menu.values())
            if rec['decision'] == 'move' and rec['action_type'] not in STRICT_CATEGORIES:
                n_excluded += 1
                continue
            menu = {target: c for target, c in menu.items() if c in STRICT_CATEGORIES}
            count = Counter(menu.values())
            for group, members in GROUPS.items():
                k = sum(count[x] for x in members)
                selected = rec['action_type'] in members
                assert not selected or (k > 0 and rec['decision'] == 'move')
                if k:
                    s = stats[group]
                    s['opportunities'] += 1
                    s['selected'] += int(selected)
                    s['uniform_baseline_sum'] += k / (len(menu) + 1)
    max_step = max(r['step'] for h in histories for r in h)
    target = state.get('convergence_step')
    if target is None or target < 0:
        target = max_step
    assert 0 <= target <= max_step
    for group, s in stats.items():
        n = s['opportunities']
        s['conditional_rate'] = s['selected']/n if n else None
        s['uniform_baseline_mean'] = s['uniform_baseline_sum']/n if n else None
    return dict(model=model_label or {**MODELS, **TEMPORARY_MODELS}[model],
                model_key=model, seed=seed, condition=condition,
                gsd_level=gsd_level if gsd_level is not None else (2 if model in TEMPORARY_MODELS else 1),
                temporary_substitution=(model in TEMPORARY_MODELS if temporary_substitution is None
                                        else temporary_substitution),
                source=run.relative_to(root).as_posix(), source_sha256=digest.hexdigest(),
                decisions=n_decisions, moves=n_moves, excluded_zero_decisions=n_excluded,
                behavioral_decisions=n_decisions-n_excluded, excluded_zero_options=n_excluded_options,
                last_recorded_step=max_step,
                macro_evaluation_step=target, macro=macro_metrics(histories, target), categories=stats)


def moments(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), mean=statistics.mean(values) if values else None,
                sd=statistics.stdev(values) if len(values)>1 else None)


def summarize(runs, field='conditional_rate'):
    rows = []
    for condition in ['Absent', 'Present']:
        for model in [*MODELS.values(), *TEMPORARY_MODELS.values()]:
            selected = [r for r in runs if r['model']==model and r['condition']==condition]
            row = dict(model=model, condition=condition, n=len(selected),
                       gsd_level=selected[0]['gsd_level'],
                       temporary_substitution=selected[0]['temporary_substitution'],
                       seeds=sorted(r['seed'] for r in selected),
                       opportunity_counts={g: sum(r['categories'][g]['opportunities'] for r in selected) for g in GROUPS},
                       alpha_pref=moments([r['alpha_fit']['alpha'] for r in selected if 'alpha_fit' in r]),
                       alpha_boundary_runs=sum(r.get('alpha_fit',{}).get('alpha_on_boundary',False) for r in selected),
                       macro={key: moments([r['macro'][key] for r in selected]) for key in ['poa','gpop']},
                       categories={g: moments([r['categories'][g][field] for r in selected]) for g in GROUPS})
            rows.append(row)
    return rows



def report_only_rows(root):
    """Keep published baseline endpoints visible without inventing choice statistics."""
    import re
    rows = []
    for key, label in [('gpt-5.6-terra', 'GPT-5.6-Terra')]:
        source = root / 'Data' / 'prompt_groups' / 'original' / key / 'Summary_Report.md'
        baseline = source.read_text().split('## Table 2:')[0]
        for condition, tag in [('Absent', 'no_bbs'), ('Present', 'with_bbs')]:
            pattern = rf'\| \*\*{re.escape(key)} \({tag}, Var 0\.7, gsd1, seed42\)\*\* \| ([0-9.]+) \| ([0-9.]+) \|'
            matches = re.findall(pattern, baseline)
            if len(matches) != 1:
                raise ValueError(f'Expected one baseline report row: {key}, {condition}')
            poa, gpop = map(float, matches[0])
            rows.append(dict(model=label, condition=condition, n=1, seeds=[42],
                             report_only=True, gsd_level=1, temporary_substitution=False,
                             source=source.relative_to(root).as_posix(),
                             unavailable_reason='Baseline trajectories and simulation_state.json unavailable; reported rounded macro values only.',
                             opportunity_counts={g: None for g in GROUPS},
                             alpha_pref=moments([]), alpha_boundary_runs=0,
                             macro={k: moments([v]) for k,v in [('poa',poa),('gpop',gpop)]},
                             categories={g: moments([]) for g in GROUPS}))
    return rows

def find_font(filename, font_dir=None):
    roots = [Path(font_dir)] if font_dir else []
    aliases = {'times.ttf':'Times New Roman.ttf', 'timesbd.ttf':'Times New Roman Bold.ttf',
               'timesbi.ttf':'Times New Roman Bold Italic.ttf', 'cour.ttf':'Courier New.ttf'}
    native = Path('/System/Library/Fonts/Supplemental') / aliases.get(filename, filename)
    roots += [Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts',
              Path('/usr/share/fonts/truetype/msttcorefonts')]
    for root in roots:
        path = root / filename
        if path.exists():
            return path
    if native.exists():
        return native
    raise FileNotFoundError(f'{filename} not found. Use --font-dir with Times New Roman and Courier New TTF files.')


def display(s, macro=False, signed=False, single_marker=True):
    if s['mean'] is None:
        return 'NA'
    factor, digits = (1,4) if macro else (100,2)
    number = f"{s['mean']*factor:+.{digits}f}" if signed else f"{s['mean']*factor:.{digits}f}"
    if s['sd'] is None:
        return number + ('*' if single_marker else '')
    return number + ' ± ' + f"{s['sd']*factor:.{digits}f}"


def render_table(rows, output, excess=False, font_dir=None, runs=None, include_recovery=False):
    from PIL import Image, ImageDraw, ImageFont
    marl_row = next((r for r in rows if r.get('reference_type')=='marl_trained'), None)
    scale = 3
    macro_keys = ['poa', 'welfare_recovery', 'gpop'] if include_recovery else ['poa', 'gpop']
    preference_col = 3 + len(macro_keys)
    behavior_col = preference_col + 1
    widths = [160, 275, 50] + [180]*len(macro_keys) + [170] + [166]*6
    width = sum(widths) + 40
    height = 1900
    img = Image.new('RGB', (width*scale, height*scale), 'white')
    draw = ImageDraw.Draw(img)
    names = {'normal':'times.ttf','bold':'timesbd.ttf','italic':'timesbi.ttf','mono':'cour.ttf'}
    font_cache = {}
    def font(kind,size):
        key=(kind,size)
        if key not in font_cache:
            font_cache[key]=ImageFont.truetype(str(find_font(names[kind],font_dir)),round(size*scale))
        return font_cache[key]
    def text(x,y,value,kind='normal',size=21,anchor='mm',max_width=None):
        while max_width and draw.textlength(value,font=font(kind,size)) > max_width*scale:
            size -= 0.25
        draw.text((round(x*scale),round(y*scale)),value,font=font(kind,size),fill='black',anchor=anchor)
    def line(x1,y,x2,weight=0.8):
        draw.line((x1*scale,y*scale,x2*scale,y*scale),fill='black',width=max(1,round(weight*scale)))
    edges=[20]
    for w in widths: edges.append(edges[-1]+w)
    centers=[(a+b)/2 for a,b in zip(edges,edges[1:])]
    def lines_at(x,y,values,kind='bold',size=21,leading=23):
        for i,value in enumerate(values): text(x,y+i*leading,value,kind,size)
    line(edges[0],5,edges[-1],1.5)
    lines_at((edges[3]+edges[preference_col])/2,25,['Macro-level','Outcomes'])
    units = 'Excess Choice (pp)' if excess else 'Conditional Choice (%)'
    lines_at(centers[preference_col],25,['Preference','Weight'])
    lines_at((edges[behavior_col]+edges[behavior_col+3])/2,25,['Pro-Social',units])
    lines_at((edges[behavior_col+3]+edges[behavior_col+6])/2,25,['Anti-Social',units])
    for a,b in [(3,preference_col),(preference_col,behavior_col),(behavior_col,behavior_col+3),(behavior_col+3,behavior_col+6)]:
        line(edges[a]+5,68,edges[b]-5)
    macro_headers = [['PoA'], ['R ↑'], ['Gpop']] if include_recovery else [['PoA'], ['Gpop']]
    headers=[['Social','Interaction'],['Model'],['Runs','n']]+macro_headers+[
             ['α'],['Altruistic','Actions'],['Win-Win'],['Total'],['Egoistic','Actions'],['Lose-Lose'],['Total']]
    for x,labels in zip(centers,headers):
        lines_at(x,94 if len(labels)>1 else 105,labels)
    line(edges[0],136,edges[-1],1.1)
    y=136
    for condition in ['Absent','Present']:
        for group_index in range(4):
            if y>136: line(edges[0],y,edges[-1],1.3 if condition=='Present' and group_index==0 else 0.8)
            label=['Group 1: Altruistic Optimizers','Group 2: Adaptive Egoists',
                   'Additional models: temporary GSD=2 runs; Terra baseline report only',
                   'Reference baselines: human sessions and MARL'][group_index]
            text(edges[0]+5,y+18,label,'italic',22,'lm')
            y+=36
            if group_index < 2:
                model_names = list(MODELS.values())[group_index*4:group_index*4+4]
                subset = [r for r in rows if r['condition']==condition and r['model'] in model_names]
            elif group_index == 2:
                subset = [r for r in rows if r['condition']==condition and
                          not r.get('reference') and (r.get('report_only') or r.get('temporary_substitution'))]
            else:
                subset = [r for r in rows if r['condition']==condition and r.get('reference')]
            padding = max(0, 2-len(subset))*16.5
            lines_at(centers[0],y+len(subset)*16.5+padding-13,['Message Board',condition],kind='normal',size=21)
            y += padding
            for row in subset:
                text(centers[1],y+17,row['model'],'mono',18.5,max_width=widths[1]-14)
                text(centers[2],y+17,str(row['n']) if row['n'] is not None else '--',size=21)
                for i,key in enumerate(macro_keys): text(centers[3+i],y+17,display(row['macro'][key],macro=True,single_marker=row['n'] is not None),size=19,max_width=widths[3+i]-14)
                text(centers[preference_col],y+17,display(row['alpha_pref'],macro=True),size=19,max_width=widths[preference_col]-14)
                for i,key in enumerate(GROUPS):
                    text(centers[behavior_col+i],y+17,display(row['categories'][key],signed=excess),size=19 if excess else 20,max_width=widths[behavior_col+i]-14)
                y+=33
            y += padding
    line(edges[0],y+2,edges[-1],1.5)
    notes=[
        'LLM entries are unweighted seed means ± sample SD. * One run/session only; SD is not estimable. No significance tests are shown.',
        'α: first-round preference fit; full original menus, including zero changes and stay. β and stay intercept γ are jointly fitted; α is bounded [0,1].',
        'α weights others’ aggregate utility relative to own utility; it is not an action percentage. Behavioral columns use all recorded rounds after filtering.',
        ('Behavioral columns: observed conditional choice minus uniform baseline; units are percentage points (pp).' if excess else
         'Behavioral columns: P(select category | at least one feasible move of that category exists); units are percent (%).'),
        ('Uniform baseline: category destinations / (strict nonzero destinations + one stay option), evaluated on the observed states.' if excess else
         'Stay and other choices count as non-selection when an opportunity exists. No-opportunity decisions are excluded per category.'),
        'Total is conditioned on the category union; it is NOT the sum of the preceding two columns. Different columns have different denominators.',
        'LLM PoA and Gpop: same-seed outcomes at the recorded convergence step (last step if unavailable); neither is baseline-subtracted.',
        'Luna and Opus: temporary GSD=2, seed42 substitutes; all columns use those same runs. They are not baseline GSD=1 estimates.',
        'Each GSD=2 run contains 225 recorded decisions (one per agent); no between-seed SD is available.',
        'Terra: GSD=1, seed42 macro values copied from its report; NA behavior because raw trajectories are unavailable. Original group labels retained.',
        'Human: one high-variance session per board condition, H=22, population 99/98 (absent/present); final logged state and recorded decisions.',
        'Human PoA uses the exact optimum for the recorded population; Gpop uses that population. Human α uses the same free-β/free-γ model.',
        (f"MARL: payoff-informed sequential Double DQN; {marl_row['n']} training seeds, each averaged over {marl_row['evaluation_count']//marl_row['n']} evaluations. Mean ± SD is across policies."
         if marl_row else
         'MARL: original reported macro values remain unverified; archived validation logs do not reproduce them. Independent run count is unknown.'),
        ('MARL: same initial resident map, varying order; own utility reward, greedy policy, 10-round cap. Separate softmax and new-city checks are available.'
         if any(r.get('reference_type')=='marl_trained' for r in rows) else
         'MARL logs record reward Gini, not Gpop; choice states/actions are absent, so conditional rates, excess choice and fitted α remain NA.'),
        'Seeds: DeepSeek/Gemini 42-46,49-51; Claude/o3 42-51; GLM 42-46; Qwen3-8B 42-52; Qwen2.5-32B/Qwen3-32B 42 only.',
        f'LLM scope: var0.7; {len(runs)} trajectory runs (108 baseline + 4 GSD=2); all recorded steps. Macro outcomes use complete trajectories.',
        'Behavioral columns: zero-change moves (either utility; tolerance 1e-9) and decisions selecting them are excluded; stay is retained.',
        f"LLM behavioral sample: {sum(r['behavioral_decisions'] for r in runs):,} / {sum(r['decisions'] for r in runs):,} decisions. Altruistic = costly sacrifice; Egoistic = strict selfish gain.",
    ]
    if include_recovery:
        notes[7:7] = [
            'R = (η - s)/(1 - s), η = existing PoA and s = 1/(1 + 1/√3) ≈ 0.6339746: Grauwin et al. (2009), Table 1; m=0.5, α=0, T→0.',
            'R=0 matches the selfish stationary reference; R=1 reaches the ideal. Shared asymptotic reference, including Human/MARL; not an exact finite-system baseline.',
            'R SD = PoA SD/(1-s), with the same replication units; baseline approximation uncertainty is excluded. R measures welfare recovery, not altruistic motives.',
        ]
    if marl_row:
        notes += [
            f"MARL shown: {marl_row.get('training_episodes', 4096):,} episodes per seed; checkpoint selected by validation reward. Training convergence is not established.",
            'Convergence-focused retraining is a separate experiment; its held-out results are not yet included in this table.',
        ]
    for i,note in enumerate(notes):
        assert draw.textlength(note,font=font('normal',17)) < (width-40)*scale
        text(22,y+29+i*22,note,size=17,anchor='lm')
    assert y+29+len(notes)*22 <= height
    img=img.crop((0,0,width*scale,round((y+29+len(notes)*22)*scale)))
    output.parent.mkdir(parents=True,exist_ok=True)
    img.save(output,dpi=(300,300))


def compute(root, out=None):
    runs=[]
    sources=manifest(root)
    for i,(model,seed,condition,path) in enumerate(sources,1):
        runs.append(compute_run(root,model,seed,condition,path))
        if i%12==0 or i==len(sources): print(f'Validated {i}/{len(sources)} runs',flush=True)
    reports=report_only_rows(root)
    payload=dict(schema_version=5, zero_policy=ZERO_POLICY,
                 scope='108 original baseline runs + 4 temporary Luna/Opus GSD=2 runs; var0.7, all recorded decisions; Terra report-only',
                 units='Rates in [0,1]; macro outcomes dimensionless',
                 n_runs=len(runs),n_decisions=sum(r['decisions'] for r in runs),
                 n_behavioral_decisions=sum(r['behavioral_decisions'] for r in runs),
                 n_excluded_zero_decisions=sum(r['excluded_zero_decisions'] for r in runs),
                 validation='Every chosen move category reconstructed and matched; 225 agents per run.',
                 runs=runs,report_only_rows=reports,
                 summary=summarize(runs)+reports)
    assert sum(r['decisions'] for r in runs if not r['temporary_substitution'])==92475
    from alpha_estimates import attach_alpha
    attach_alpha(payload, root, Path(out) if out else HERE)
    from reference_baselines import build_references, reference_rows
    payload['reference_baselines'] = build_references(root, Path(out) if out else HERE)
    payload['summary'] += reference_rows(payload['reference_baselines'])
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root')
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--font-dir')
    args=p.parse_args()
    result=compute(project_root(args.project_root), args.out)
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/'conditional_probability_results.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    render_table(result['summary'],args.out/'conditional_probability.png',font_dir=args.font_dir,runs=result['runs'])
    print(f'Saved {path} and conditional_probability.png',flush=True)


if __name__=='__main__': main()
