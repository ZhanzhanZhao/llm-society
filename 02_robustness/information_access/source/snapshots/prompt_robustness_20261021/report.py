"""Offline prompt sensitivity report from saved decisions; no model access."""
from pathlib import Path
from datetime import datetime, timezone
from html import escape
import json
import math

ROOT=Path(__file__).resolve().parent
EPS=1e-9
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def u(n,h):return 2*n/h if n/h<=.5 else 1.5-n/h
def welfare(p,h):return sum(n*u(n,h) for n in p)
def category(ds,dw):
    if abs(ds)<=EPS or abs(dw)<=EPS:return None
    return ('altruistic' if ds<0 else 'win_win') if dw>0 else ('egoistic' if ds>0 else 'lose_lose')

def summarize(folder,plan):
    state=read(folder/'simulation_state.json')
    if state['n_failed_decisions']:return dict(status='completed_with_failures',failed_decisions=state['n_failed_decisions'])
    h=plan['capacity'];nb=plan['num_blocks'];moves=helping=selfish=attempts=decisions=0
    acc={k:[0,0.,0] for k in ('altruistic','win_win','egoistic','lose_lose')}
    for file in (folder/'trajectories').glob('R*.json'):
        for r in read(file)['migration_history']:
            cur,to=int(r['from_block']),int(r['to_block']);decisions+=1
            pops=[int(r['context']['true_block_state'][str(i)]['population']) for i in range(nb)]
            w=welfare(pops,h);before=u(pops[cur],h);opts={}
            for b in range(nb):
                if b==cur or pops[b]>=h:continue
                after=pops.copy();after[cur]-=1;after[b]+=1
                ds=u(after[b],h)-before;dw=welfare(after,h)-w
                c=category(ds,dw)
                if c:opts[b]=c
                if b==to:
                    moves+=1;helping+=dw>EPS and ds<=EPS;selfish+=ds>EPS and dw<-EPS
            attempts+=int(r.get('attempted_block',to))!=to
            if to==cur or to in opts:
                for k,v in acc.items():
                    n=sum(c==k for c in opts.values())
                    if n:v[0]+=opts.get(to)==k;v[1]+=n/(len(opts)+1);v[2]+=1
    steps=read(folder/'step_log.json')
    final=steps[-1]['actions'][-1]['density_after']
    populations=[round(d*h) for d in final]
    eta=welfare(populations,h)/plan['population'];s=1/(1+math.sqrt(1/3))
    return dict(status='completed',rounds=state['last_completed_step']+1,decisions=decisions,moves=moves,
        eta=eta,R=(eta-s)/(1-s),helping_moves=helping,selfish_moves=selfish,
        helping_percent=100*helping/moves if moves else None,selfish_percent=100*selfish/moves if moves else None,
        unsuccessful_move_attempts=attempts,final_population=populations,
        ec={k:dict(selected=a,uniform_baseline_sum=b,opportunities=n,excess_pp=100*(a-b)/n if n else None) for k,(a,b,n) in acc.items()})

def table(headers,rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</table></div>'
def fmt(x):return '—' if x is None else f'{x:.4f}'

def main():
    rows=[]
    for r in read(ROOT/'baseline_rows.json'):
        rows.append(dict(variant='original',visibility=r['visibility'],board=r['board'],status='completed',source='reused',
            eta=r['poa'],R=r['r'],rounds=r['rounds'],decisions=r['decisions'],moves=r['moves'],ec=r['ec'],
            helping_percent=r.get('helping_percent'),selfish_percent=r.get('selfish_percent')))
    for variant in ('paraphrase','reordered'):
        root=ROOT/'results'/variant
        if (root/'run_plan.json').exists():
            plan=read(root/'run_plan.json')
            for job in plan['jobs']:
                folder=root/job['path'];row=dict(variant=variant,visibility=job['visibility'],board=job['board'],source='new',status='queued')
                if (folder/'simulation_state.json').exists():row.update(summarize(folder,plan))
                elif (folder/'progress.json').exists():row.update(read(folder/'progress.json'))
                rows.append(row)
        else:
            rows += [dict(variant=variant,visibility=v,board=b,status='queued',source='new') for v in ('all','neighborhood','own') for b in (False,True)]
    pairs=[]
    for variant in ('original','paraphrase','reordered'):
        for v in ('all','neighborhood','own'):
            found={r['board']:r for r in rows if r['variant']==variant and r['visibility']==v and r['status']=='completed'}
            if len(found)!=2:continue
            off,on=found[False],found[True]
            delta={k:on[k]-off[k] if on.get(k) is not None and off.get(k) is not None else None for k in ('eta','R','helping_percent','selfish_percent')}
            delta.update({k:on['ec'][k]['excess_pp']-off['ec'][k]['excess_pp'] if on['ec'][k]['excess_pp'] is not None and off['ec'][k]['excess_pp'] is not None else None for k in off['ec']})
            pairs.append(dict(variant=variant,visibility=v,delta=delta))
    result=dict(updated_at=datetime.now(timezone.utc).isoformat(),rows=rows,pairs=pairs,
        new_completed=sum(r['source']=='new' and r['status']=='completed' for r in rows),new_planned=12,reused=6,
        metric_note='EC uses the original strict-move-menu baseline with stay retained. Alpha is not estimated in this sensitivity report. All shares are percentages of realized moves; no-move cells are undefined.',
        scope='Same initial city and seed 42 across prompt conditions. Results are descriptive prompt sensitivity, not repeated-seed uncertainty.')
    write(ROOT/'analysis.json',result)
    labels={'all':'全局','neighborhood':'邻域','own':'本区','original':'原提示词','paraphrase':'等义改写','reordered':'顺序调整'}
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>提示词鲁棒性</title><style>body{font:16px system-ui,"Microsoft YaHei";line-height:1.8;max-width:1200px;margin:32px auto;padding:0 24px;color:#203040}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:right;white-space:nowrap}th{background:#edf4f1}th:first-child,td:first-child{text-align:left}.note{background:#edf4f1;padding:16px}</style><body><h1>提示词鲁棒性：视野 × 有无留言板</h1>'
    html+=f'<p>Qwen3-8B · 225居民 · seed 42 · 三档视野 × 两种留言板条件。新增完成 {result["new_completed"]}/12；原提示词复用6组。</p><p class="note">等义改写：改写社会情境、决策提醒和解释要求。顺序调整：把集体收益说明前移，并将决策规则移到历史信息之前。其余规则、可见信息、初始布局、采样设置与停止条件保持一致。</p>'
    html+=table(['提示词','视野','留言板','状态','轮数','η','R','帮助%','利己%','牺牲EC','利己EC'],[[labels[r['variant']],labels[r['visibility']],'有' if r['board'] else '无',r['status'],r.get('rounds','—'),*[fmt(r.get(k)) for k in ('eta','R','helping_percent','selfish_percent')],*[fmt(r.get('ec',{}).get(k,{}).get('excess_pp')) for k in ('altruistic','egoistic')]] for r in rows])
    html+='<h2>有板 − 无板：配对变化</h2>'+table(['提示词','视野','ΔR','Δ帮助比例（百分点）','Δ牺牲EC','Δ利己EC'],[[labels[p['variant']],labels[p['visibility']],*[fmt(p['delta'][k]) for k in ('R','helping_percent','altruistic','egoistic')]] for p in pairs])
    html+='<p>只用完成且没有格式失败的配对。每个条件一个种子；原提示词和改写分别报告，结论是否稳定按差值方向逐项判断。最终报告附完整轨迹回放核查。α不在本次敏感性报告中重新拟合。</p><p><a href="plan.json">实验设置</a> · <a href="paraphrase.diff">等义改写原文差异</a> · <a href="reordered.diff">顺序调整差异</a> · <a href="analysis.json">分析数据</a> · <a href="status.json">运行状态</a></p></body></html>'
    (ROOT/'report.html').write_text(html,encoding='utf-8')
    print(json.dumps(dict(new_completed=result['new_completed'],new_planned=12,reused=6)))

if __name__=='__main__':main()
