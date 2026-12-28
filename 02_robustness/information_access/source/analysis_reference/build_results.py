"""Prepare updated analyses, figures, and LaTeX tables from audited endpoints."""
from pathlib import Path
from datetime import datetime,timezone
import json
from current_data import load_current

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
P=ROOT/'qwen3_schelling_package/experiments/prompt_robustness_20261021'
D=ROOT/'qwen3_schelling_package/experiments/deepseek_visibility_20261021_r2'
VIS=('all','neighborhood','own')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def value(v,n=4):return '--' if v is None else f'{v:.{n}f}'
def export_table(name,caption,rows,group_key):
    lines=['% Generated from independently verified completed societies. Failed endpoints are missing, never zero.',
        r'\begin{table}[htbp]',r'\centering',r'\small',r'\caption{'+caption+'}',r'\label{tab:'+name+'}',
        r'\begin{tabular}{lllrrrr}',r'\toprule',
        r'Condition & Visibility & Board & $\eta$ & Moves & Helping (\%) & Selfish (\%) \\',r'\midrule']
    names={'all':'Full','neighborhood':'Neighborhood','own':'Own block'}
    for row in rows:
        good=row['status'] in ('completed','verified')
        condition=row[group_key]
        if group_key=='variant':condition={'original':'Original','paraphrase':'Paraphrase','reordered':'Reordered'}[condition]
        cells=[condition,names[row['visibility']],'On' if row['board'] else 'Off',value(row.get('eta')) if good else '--',
            str(row.get('moves','--')) if good else '--',value(row.get('helping_percent'),2) if good else '--',value(row.get('selfish_percent'),2) if good else '--']
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (OUT/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
def main():
    verified=read(OUT/'verification.json');assert verified['status']=='passed'
    p,d,combined=load_current()
    write(OUT/'combined_verification.json',combined)
    write(OUT/'prompt_current.json',p);write(OUT/'deepseek_current.json',d)
    assert verified['verified_new_prompt_societies']==11
    assert verified['verified_new_deepseek_societies']==5
    prompt_comparisons=[]
    for variant in ('original','paraphrase','reordered'):
        cells={(r['visibility'],r['board']):r for r in p['rows'] if r['variant']==variant and r['status']=='completed'}
        for board in (False,True):
            full,own=cells['all',board],cells['own',board]
            prompt_comparisons.append(dict(variant=variant,board=board,full_eta=full['eta'],own_eta=own['eta'],
                delta_own_minus_full=own['eta']-full['eta'],own_lower=own['eta']<full['eta']))
    assert all(r['own_lower'] for r in prompt_comparisons)
    original_board=[]
    for variant in ('original','paraphrase','reordered'):
        cells={r['board']:r for r in p['rows'] if r['variant']==variant and r['visibility']=='own' and r['status']=='completed'}
        original_board.append(dict(variant=variant,off=cells[False]['eta'],on=cells[True]['eta'],delta=cells[True]['eta']-cells[False]['eta']))
    failures=[]
    for batch in verified['audits']:
        for excluded in batch['excluded']:
            failures.append(dict(batch=batch['variant'],visibility=excluded['visibility'],board=excluded['board'],
                error_type=excluded['progress']['error_type'],error=excluded['progress']['error'],started_decisions=excluded['started_decisions']))
    recovered_jobs={r['job'] for r in combined['recovered']}
    for failure in failures:
        failure['recovered']=('qwen' if failure['batch']=='reordered' else 'deepseek') in recovered_jobs
    missing=[f for f in failures if not f['recovered']]
    pairs=[]
    for visibility in VIS:
        selected={r['board']:r for r in d['rows'] if r['source']=='new' and r['visibility']==visibility and r['status']=='verified'}
        if len(selected)==2:
            off,on=selected[False],selected[True]
            pairs.append(dict(model='DeepSeek-Reasoner',visibility=visibility,off=off['eta'],on=on['eta'],
                delta_eta=on['eta']-off['eta'],delta_R=on['R']-off['R'],
                helping_percent_delta=None if on['helping_percent'] is None or off['helping_percent'] is None else on['helping_percent']-off['helping_percent']))
    result=dict(updated_at=datetime.now(timezone.utc).isoformat(),status='all_verified' if not missing else 'repair_in_progress',
        new_planned=21,new_verified=combined['new_verified'],new_verified_decisions=combined['new_verified_decisions'],reused=6,
        prompt_verified=p['new_completed'],prompt_failed=12-p['new_completed'],deepseek_verified=d['verified_deepseek'],deepseek_failed=6-d['verified_deepseek'],
        prompt_visibility_comparisons=prompt_comparisons,prompt_own_board_comparisons=original_board,
        deepseek_rows=[r for r in d['rows'] if r['source']=='new'],deepseek_pairs=pairs,
        prompt_rows=p['rows'],cross_model_rows=d['rows'],
        failures=missing,failure_history=failures,recovered=combined['recovered'],verification='combined_verification.json',scope='All comparisons use seed 42. Mandatory-report S8 is separate from optional-board experiments.')
    write(OUT/'results.json',result)
    from paper_figures import render_figures
    render_figures(result)
    prompt_note='The reordered neighborhood board-on endpoint was recovered from its exact saved prefix with a syntax-only response repair.' if 'qwen' in recovered_jobs else 'The reordered neighborhood board-on endpoint is missing after a format failure.'
    ds_note='The own-block board-on endpoint was recovered from its exact saved prefix after transient API errors.' if 'deepseek' in recovered_jobs else 'The own-block board-on endpoint is still being recovered after API errors.'
    export_table('prompt_robustness_results',f'Prompt sensitivity under the optional-board protocol, seed 42. {6+p["new_completed"]} societies completed and passed trajectory replay. '+prompt_note+' Dashes in behavioral shares denote no realized moves.',p['rows'],'variant')
    export_table('deepseek_visibility_results',f'Cross-model optional-board ablation, seed 42. {6+d["verified_deepseek"]} societies completed and passed trajectory replay. '+ds_note+' Model-native inference settings differ; dashes in behavioral shares also denote no realized moves.',d['rows'],'model')
    write(OUT/'artifact_verification.json',dict(source='combined_verification.json',prompt_plot_verified_points=6+p['new_completed'],prompt_plot_missing_points=12-p['new_completed'],
        deepseek_plot_verified_points=6+d['verified_deepseek'],deepseek_plot_missing_points=6-d['verified_deepseek'],source_tables={'prompt_robustness_results.tex':18,'deepseek_visibility_results.tex':12},new_model_calls=0))
    print(json.dumps(dict(new_verified=result['new_verified'],new_verified_decisions=result['new_verified_decisions'],failures=len(missing),prompt_full_to_own_lower='6 of 6 comparisons',artifacts=str(OUT))))
if __name__=='__main__':main()
