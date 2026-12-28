"""Check every successful decision against saved native API response evidence."""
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
        request=record['request'];prompt=request['contents'][0]['parts'][0]['text']
        assert request==dict(contents=[dict(role='user',parts=[dict(text=prompt)])],generationConfig=dict(maxOutputTokens=32768,thinkingConfig=dict(thinkingLevel='high')))
        assert hashlib.sha256(prompt.encode()).hexdigest()==record['prompt_sha256']
        if 'response' not in record:continue
        body=record['response'];assert accepted_model(body['modelVersion']);models.add(body['modelVersion'])
        for key in ('promptTokenCount','candidatesTokenCount','thoughtsTokenCount'):totals[key]+=body.get('usageMetadata',{}).get(key,0)
        candidates=body.get('candidates') or []
        if len(candidates)!=1 or candidates[0].get('finishReason')!='STOP':continue
        final=''.join(p.get('text','') for p in candidates[0].get('content',{}).get('parts',[]) if not p.get('thought')).strip()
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
    assert usage['prompt_tokens']==totals['promptTokenCount']
    assert usage['completion_tokens']==totals['candidatesTokenCount']+totals['thoughtsTokenCount']
    result=dict(status='passed',model=API_MODEL,thinking_level='high',decisions=decisions,returned_models=sorted(models),usage=dict(totals),checked_at=datetime.now(timezone.utc).isoformat())
    (folder/'api_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path);p.add_argument('--all',action='store_true');a=p.parse_args()
    folders=[ROOT/'results'/job['path'] for job in read(ROOT/'results/run_plan.json')['jobs']] if a.all else [a.folder]
    print(json.dumps([check(folder) for folder in folders]))
