"""Check every successful decision against saved Chat Completions response evidence."""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import argparse,gzip,hashlib,json,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'package/sim'))
from capped_llm import accepted_model,API_MODEL
from response_parser import parse_decision
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def check(folder):
    responses={};totals=Counter();models=set();by_record={};used=set()
    for path in sorted((folder/'api_records').glob('*.json.gz')):
        with gzip.open(path,'rt',encoding='utf-8') as f:record=json.load(f)
        assert record['requested_model']==API_MODEL
        request=record['request'];prompt=request['messages'][0]['content']
        assert request==dict(model=API_MODEL,messages=[dict(role='user',content=prompt)],max_completion_tokens=32768)
        assert hashlib.sha256(prompt.encode()).hexdigest()==record['prompt_sha256']
        if 'response' not in record:continue
        body=record['response'];assert accepted_model(body['model']);models.add(body['model'])
        for key in ('prompt_tokens','completion_tokens'):totals[key]+=(body.get('usage') or {}).get(key,0) or 0
        totals['reasoning_tokens']+=((body.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens',0) or 0
        totals['cached_tokens']+=((body.get('usage') or {}).get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
        candidates=body.get('choices') or []
        if len(candidates)!=1 or candidates[0].get('finish_reason')!='stop':continue
        final=(candidates[0].get('message',{}).get('content') or '').strip()
        responses[(record['prompt_sha256'],final)]=body
        by_record[path.name]=(record['prompt_sha256'],final)
    decisions=0
    for path in (folder/'calls').glob('*.json'):
        call=read(path);assert call['valid']
        digest=hashlib.sha256(call['prompt'].encode()).hexdigest()
        assert (digest,call['response']) in responses
        assert call['api_record'] not in used
        assert by_record[call['api_record']]==(digest,call['response'])
        used.add(call['api_record'])
        parsed,repairs=parse_decision(call['response'],read(folder/'effective_config.json')['schelling_model']['num_blocks'])
        assert parsed==call['decision'] and repairs==call['format_repairs'];decisions+=1
    assert decisions
    usage=read(folder/'api_usage.json')
    assert usage['prompt_tokens']==totals['prompt_tokens']
    assert usage['completion_tokens']==totals['completion_tokens']
    assert usage['cached_tokens']==totals['cached_tokens']
    assert usage['reasoning_tokens']==totals['reasoning_tokens']
    result=dict(status='passed',model=API_MODEL,reasoning_effort='provider_default',decisions=decisions,returned_models=sorted(models),usage=dict(totals),checked_at=datetime.now(timezone.utc).isoformat())
    (folder/'api_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path);p.add_argument('--all',action='store_true');a=p.parse_args()
    folders=[ROOT/'results'/job['path'] for job in read(ROOT/'results/run_plan.json')['jobs']] if a.all else [a.folder]
    print(json.dumps([check(folder) for folder in folders]))
