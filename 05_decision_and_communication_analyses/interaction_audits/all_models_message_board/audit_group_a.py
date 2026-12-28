"""Offline audit of first-round logs; no model calls. Lexical screens are descriptive."""
import json,random,re,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'Code_modification/social_choice_experiment_complete/work/society/Self-organization of LLM society'
OUT=Path(__file__).resolve().parent
TAB=json.loads((ROOT/'Code_modification/social_choice_export/excess_choice_results.json').read_text())
MODELS=['DeepSeek-Reasoner','Gemini-2.5-Pro','o3-mini']
def util(n):return n/25 if n<=25 else 1.5-n/50
def welfare(p):return sum(n*util(n) for n in p)
def cat(x,y,stay):
 if stay:return 'stay'
 if abs(x)<1e-9 or abs(y)<1e-9:return 'boundary'
 return 'altruistic' if x<0 and y>0 else 'win_win' if x>0 and y>0 else 'egoistic' if x>0 and y<0 else 'lose_lose'
def normalize(r,actor,src,seed,index):
 p=[r['context']['options_considered'][str(i)]['population'] for i in range(9)]
 f=int(r['from_block']);t=int(r['to_block']);post=p.copy()
 if f!=t:post[f]-=1;post[t]+=1
 dx=util(post[t])-util(p[f]);dy=welfare(post)-welfare(p)
 raw=r['thinking'];prose=re.sub(r'\[LIKE_POST[^\]]*\]', '', raw).split('[POST]',1)[0]
 refs=bool(re.search(r'\b(board|message|messages|post|posts|likes|liked|popular|support|endors|coordinat)',prose,re.I))
 return dict(seed=seed,actor=actor,decision_1based=index,source=str(src.relative_to(ROOT)),population_before=p,population_after=post,origin=f,destination=t,delta_self=round(dx,8),delta_welfare=round(dy,8),category=cat(dx,dy,f==t),thinking=raw,board_snapshot=r['context'].get('message_board_snapshot'),explicit_communication_lexical_hit=refs, strict_board_reference=bool(re.search(r'\b(?:board|messages?|posts?)\b',prose,re.I)))
runs=[]; records={}; checks=[]
for run in TAB['runs']:
 if run['model'] not in MODELS:continue
 directory=BASE/run['source']/'trajectories'
 if not directory.exists():directory=ROOT/run['source']/'trajectories'
 raw={p.stem:next(r for r in json.loads(p.read_text())['migration_history'] if r['step']==0) for p in directory.glob('R*.json')}
 order=sorted(raw,key=lambda x:int(x[1:]));random.Random(run['seed']).shuffle(order)
 rr=[normalize(raw[a],a,directory/f'{a}.json',run['seed'],i+1) for i,a in enumerate(order)]
 assert len(rr)==225
 seqerrs=[i+1 for i in range(224) if rr[i]['population_after']!=rr[i+1]['population_before']]
 checks.append(dict(model=run['model'],seed=run['seed'],condition=run['condition'],sequence_mismatches=seqerrs))
 records[run['model'],run['seed'],run['condition']]=rr
 cats=collections.Counter(r['category'] for r in rr)
 runs.append(dict(model=run['model'],seed=run['seed'],condition=run['condition'],source=run['source'],alpha=run['alpha_fit']['alpha'],categories=dict(cats),communication_refs=sum(r['explicit_communication_lexical_hit'] for r in rr),altruistic_communication_refs=sum(r['explicit_communication_lexical_hit'] and r['category']=='altruistic' for r in rr),strict_board_refs=sum(r['strict_board_reference'] for r in rr),altruistic_strict_board_refs=sum(r['strict_board_reference'] and r['category']=='altruistic' for r in rr),posts=[r for r in rr if '[POST]' in r['thinking']],first_board=rr[0]['board_snapshot']))
pairs=[]
for model in MODELS:
 seeds=sorted({r['seed'] for r in runs if r['model']==model})
 for seed in seeds:
  a=records[model,seed,'Absent'];b=records[model,seed,'Present']
  for i,(x,y) in enumerate(zip(a,b)):
   if x['destination']!=y['destination']:
    pairs.append(dict(model=model,seed=seed,same_initial_state=a[0]['population_before']==b[0]['population_before'],same_actor_order=all(x['actor']==y['actor'] for x,y in zip(a,b)),same_all_origins=all(x['origin']==y['origin'] for x,y in zip(a,b)),first_divergence_order=i+1,same_predecision_state=x['population_before']==y['population_before'],no_board=x,board=y));break
full={model: [r for (m,s,c),rs in records.items() if m==model and c=='Present' for r in rs] for model in MODELS}
result=dict(scope='First recorded round, all 225 decisions/run, full seed set in latest main table. No new API calls.',lexical_rule=r'Case-insensitive prose with LIKE_POST tags removed and before [POST] marker containing word prefix board|message|messages|post|posts|likes|liked|popular|support|endors|coordinat; not a causal measure.',runs=runs,sequence_checks=checks,first_divergence_pairs=pairs,board_altruistic_examples={m:[r for r in rs if r['category']=='altruistic' and r['explicit_communication_lexical_hit']] for m,rs in full.items()},board_counterexample_candidates={m:[r for r in rs if r['category']=='egoistic' and r['explicit_communication_lexical_hit']] for m,rs in full.items()})
result['strict_reference_rule']=r'Case-insensitive word board, message, messages, post, or posts in explanation prose; LIKE_POST tags removed; text after [POST] omitted. Text reference only, not causal influence.'
selected = [('DeepSeek-Reasoner',42,'R127'),('DeepSeek-Reasoner',46,'R12'),('DeepSeek-Reasoner',51,'R67'),('Gemini-2.5-Pro',42,'R99'),('Gemini-2.5-Pro',42,'R98'),('Gemini-2.5-Pro',44,'R144'),('o3-mini',42,'R192'),('o3-mini',42,'R68'),('o3-mini',51,'R110'),('DeepSeek-Reasoner',50,'R78')]
result['selected_examples']=[dict(model=m,**r) for m,s,a in selected for r in records.get((m,s,'Present'),[]) if r['actor']==a]
result['interpretation_notes']=['Fitted alpha rises for these three models, but full menus and trajectories differ; this is an effective parameter, not identified intrinsic preference change.', 'Same-state first-divergence pairs help rule out changed density at that decision, but treatment also changes prompt instructions and output example; actual messages are not randomized separately.', 'Many first divergences occur with empty boards. Explicit mentions and likes show expressed reasoning and endorsement, not causal mediation or binding cooperation.', 'Examples include no-board altruism becoming a board stay, harmful moves justified using board rhetoric, and increased collective emphasis within win-win choices.']
(OUT/'group_a_evidence.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
for model in MODELS:
 for cond in ['Absent','Present']:
  rs=[r for r in runs if r['model']==model and r['condition']==cond]
  print(model,cond,'runs',len(rs),'alpha',sum(r['alpha'] for r in rs)/len(rs),'A',sum(r['categories'].get('altruistic',0) for r in rs),'Arefs',sum(r['altruistic_communication_refs'] for r in rs),'refs',sum(r['communication_refs'] for r in rs),'posts',sum(len(r['posts']) for r in rs))
 print('divergences',[(p['seed'],p['first_divergence_order'],p['no_board']['category'],p['board']['category'],len(p['board']['board_snapshot'] or [])) for p in pairs if p['model']==model])
print('sequence errors',sum(bool(c['sequence_mismatches']) for c in checks))
