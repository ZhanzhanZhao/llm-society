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
