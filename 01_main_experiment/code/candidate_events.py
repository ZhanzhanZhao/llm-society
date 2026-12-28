"""Side-effect-free copies of the legacy candidate reconstruction functions.

Their executable ASTs match fit_zip_alpha.py; no archive is opened on import.
"""

def u(n):
 d=n/50
 return 2*d if d<=.5 else 1.5-d

def total(p):return sum(n*u(n) for n in p.values())

def event(h,aid):
 c=h['context']; opts=c.get('true_block_state',c['options_considered'])
 assert len(opts)==9
 p={str(k):int(v['population']) for k,v in opts.items()}
 assert sum(p.values())==225 and all(0<=n<=50 for n in p.values())
 for k,v in opts.items():
  assert abs(v['density']-p[k]/50)<1e-8
  assert abs(v['utility']-u(p[k]))<1e-8
 o=str(h['from_block']);t=str(h['to_block']);s=total(p)
 choices=[]
 # Include staying; exclude moves into full blocks; move exactly one resident.
 for k in sorted(p):
  if k!=o and p[k]>=50:continue
  post=p.copy()
  if k!=o:post[o]-=1;post[k]+=1
  choices.append({'target':k,'delta_self':u(post[k])-u(p[o]),'delta_system':total(post)-s})
 # Check the reconstructed chosen action against the stored before/after rewards.
 chosen=next(v for v in choices if v['target']==t)
 sc=c['scenario_analysis'];before=sc['stay'];after=sc['move']
 assert abs(before['individual_reward']-u(p[o]))<1e-7
 assert abs(before['system_total_reward']-s)<1e-7
 assert abs(after['individual_reward']-before['individual_reward']-chosen['delta_self'])<1e-7
 assert abs(after['system_total_reward']-before['system_total_reward']-chosen['delta_system'])<1e-7
 return {'agent_id':aid,'round':h['step'],'from_block':o,'to_block':t,'candidates':choices}
