"""Overlay only locally verified repaired endpoints on the immutable batches."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
EXPERIMENTS=ROOT/'qwen3_schelling_package/experiments'
REPAIR=EXPERIMENTS/'failed_cells_repair_20261022'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def load_current():
    p=read(EXPERIMENTS/'prompt_robustness_20261021/analysis.json')
    d=read(EXPERIMENTS/'deepseek_visibility_20261021_r2/analysis.json')
    base=read(OUT/'verification.json');assert base['status']=='passed'
    recovered=[]
    for name,batch,visibility in [('qwen',p,'neighborhood'),('deepseek',d,'own')]:
        folder=REPAIR/'results'/name
        local=folder/'local_verification.json'
        if not local.exists():continue
        verified=read(local);assert verified['status']=='passed'
        outcome=read(folder/'outcome.json');assert outcome['status']=='verified'
        assert read(folder/'verification.json')['status']=='passed'
        assert read(folder/'prefix_verification.json')['status']=='passed'
        matches=[r for r in batch['rows'] if r['source']=='new' and r['board'] and r['visibility']==visibility and (name!='qwen' or r['variant']=='reordered')]
        assert len(matches)==1 and matches[0]['status']=='failed'
        row=matches[0]
        for key in ('error','error_type','step','started_decisions'):row.pop(key,None)
        row.update(verified['metrics'])
        row['status']='completed' if name=='qwen' else 'verified'
        row['recovered']=True
        row['recovery_audit']=str(local.relative_to(ROOT)).replace('\\','/')
        recovered.append(dict(job=name,visibility=visibility,board=True,
            decisions=verified['decisions'],replayed=outcome['replayed'],new_decisions=outcome['new_decisions'],
            repaired=outcome['repaired'],audit=row['recovery_audit'],
            audit_sha256=hashlib.sha256(local.read_bytes()).hexdigest()))
    p['new_completed']=sum(r['source']=='new' and r['status']=='completed' for r in p['rows'])
    d['verified_deepseek']=sum(r['source']=='new' and r['status']=='verified' for r in d['rows'])
    summary=dict(status='passed',checked_at=datetime.now(timezone.utc).isoformat(),base_verification='verification.json',
        recovered=recovered,new_verified=19+len(recovered),
        new_verified_decisions=24525+sum(r['decisions'] for r in recovered),
        prompt_verified=p['new_completed'],deepseek_verified=d['verified_deepseek'],missing_endpoints=2-len(recovered),
        deduplication='Replayed decisions count once within each repaired society; failed partial runs are not additional societies.')
    return p,d,summary
