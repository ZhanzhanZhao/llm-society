"""Recorded native Gemini Flash-Lite High calls for the frozen simulation."""
from pathlib import Path
from datetime import datetime, timezone
from types import SimpleNamespace
import gzip, hashlib, json, os, re, threading, time
import httpx

PLATFORM='local'
API_MODEL='gemini-3.1-flash-lite'
ENDPOINT=__import__("os").environ.get("LLM_BASE_URL", "")
MAX_OUTPUT_TOKENS=32768
MAX_REQUESTS=20000
DELAYS=(5,15,30,60,120,180,240)
_lock=threading.Lock()
_requests=0
_fatal=None

class FatalAPIError(RuntimeError):pass
def now():return datetime.now(timezone.utc).isoformat()
def account_usage_usd(platform=PLATFORM):return float('nan')
def estimate_cost_usd(*args):return float('nan')
def accepted_model(name):
    name=str(name).lower()
    return name==API_MODEL or bool(re.fullmatch(re.escape(API_MODEL)+r'-(?:preview-)?\d[\d-]*',name))
def insufficient_balance(status,body):
    if status==402:return True
    error=body.get('error',body) if isinstance(body,dict) else {}
    if not isinstance(error,dict):error={'message':str(error)}
    code=str(error.get('code','')).lower()
    message=str(error.get('message','')).lower()
    return code in ('insufficient_quota','insufficient_user_quota','insufficient_balance','balance_not_enough','quota_exhausted') or any(t in message for t in ('余额不足','额度不足','配额不足','insufficient balance','insufficient quota','quota is exhausted','credit balance is too low'))

class LLM:
    def __init__(self,model_name,platform=PLATFORM,api_key=None,key_start_index=0):
        self.key=api_key or os.environ.get('GEMINI_FALLBACK_KEY')
        if not self.key:raise FatalAPIError('DMX credential is missing')
        if model_name!=API_MODEL:raise FatalAPIError('Simulation model label must match the actual requested model')
        self.model_name,self.platform,self.api_model=model_name,platform,API_MODEL
        self.http=httpx.Client(timeout=httpx.Timeout(180,connect=20),trust_env=False,follow_redirects=False)
        self.client=SimpleNamespace(close=self.http.close)
        self.n_calls=self.prompt_tokens=self.completion_tokens=self.reasoning_tokens=0
        self.sequence=0
        self.audit_dir=None
        self.returned_models=set()
    def sanitize(self,value):
        return re.sub(r'sk-[A-Za-z0-9_-]+','[REDACTED]',str(value).replace(self.key,'[REDACTED]'))[:1500]
    def usage_snapshot(self):
        if not self.audit_dir:return
        data=dict(requested_model=API_MODEL,returned_models=sorted(self.returned_models),thinking_level='high',
            provider='dmx',requests=self.sequence,successful_responses=self.n_calls,
            prompt_tokens=self.prompt_tokens,completion_tokens=self.completion_tokens,reasoning_tokens=self.reasoning_tokens,
            estimated_cost_cny=(self.prompt_tokens*1.25+self.completion_tokens*7.5)/1e6,updated_at=now())
        path=self.audit_dir.parent/'api_usage.json';temp=path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(data,indent=2),encoding='utf-8');temp.replace(path)
    def generate(self,prompt,temperature=0,max_tokens=4096):
        global _requests,_fatal
        if not isinstance(prompt,str):raise FatalAPIError('Expected an unchanged string prompt')
        request=dict(contents=[dict(role='user',parts=[dict(text=prompt)])],
            generationConfig=dict(maxOutputTokens=MAX_OUTPUT_TOKENS,thinkingConfig=dict(thinkingLevel='high')))
        for attempt in range(8):
            with _lock:
                if _fatal:raise FatalAPIError(_fatal)
                if _requests>=MAX_REQUESTS:raise FatalAPIError('Batch request ceiling reached')
                _requests+=1
            self.sequence+=1;wait=0;start=time.monotonic()
            record=dict(sequence=self.sequence,attempt=attempt+1,started_at=now(),provider='dmx',endpoint=ENDPOINT,
                requested_model=API_MODEL,thinking_level='high',prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),request=request)
            try:
                response=self.http.post(ENDPOINT,headers={'x-goog-api-key':self.key,'Content-Type':'application/json'},json=request)
                record['http_status']=response.status_code
                try:body=response.json()
                except ValueError:body={'message':response.text[:2000]}
                if response.status_code!=200:
                    record['error']=dict(message=self.sanitize(json.dumps(body,ensure_ascii=False)),
                        http_status=response.status_code,insufficient_balance=insufficient_balance(response.status_code,body))
                    if record['error']['insufficient_balance'] or response.status_code in (400,401,403):
                        with _lock:_fatal=('DMX quota exhausted' if record['error']['insufficient_balance'] else 'API rejected request: HTTP '+str(response.status_code))
                        raise FatalAPIError(_fatal)
                    if response.status_code not in (404,408,409,429,500,502,503,504):
                        raise FatalAPIError('Unexpected API status: '+str(response.status_code))
                    if attempt==7:raise FatalAPIError('Bounded transport retries exhausted: HTTP '+str(response.status_code))
                    wait=DELAYS[attempt]
                else:
                    record['response']=body
                    self.n_calls+=1
                    usage=body.get('usageMetadata',{})
                    self.prompt_tokens+=usage.get('promptTokenCount',0)
                    thoughts=usage.get('thoughtsTokenCount',0)
                    self.completion_tokens+=usage.get('candidatesTokenCount',0)+thoughts
                    self.reasoning_tokens+=thoughts
                    version=body.get('modelVersion','')
                    self.returned_models.add(version)
                    if not accepted_model(version):
                        with _lock:_fatal='Returned model identity differs: '+self.sanitize(version)
                        raise FatalAPIError(_fatal)
                    candidates=body.get('candidates') or []
                    if len(candidates)!=1 or candidates[0].get('finishReason')!='STOP':
                        raise FatalAPIError('Incomplete or ambiguous final model response')
                    final=''.join(p.get('text','') for p in candidates[0].get('content',{}).get('parts',[]) if not p.get('thought'))
                    if not final.strip():raise FatalAPIError('Empty final model response')
                    return final
            except httpx.TransportError as exc:
                record['error']=dict(type=type(exc).__name__,message=self.sanitize(str(exc)))
                if attempt==7:raise FatalAPIError('Bounded network retries exhausted') from None
                wait=DELAYS[attempt]
            except Exception as exc:
                record['exception']=dict(type=type(exc).__name__,message=self.sanitize(str(exc)))
                raise
            finally:
                record.update(ended_at=now(),elapsed_seconds=time.monotonic()-start)
                if wait:record['retry_after_seconds']=wait
                if self.audit_dir:
                    self.audit_dir.mkdir(parents=True,exist_ok=True)
                    path=self.audit_dir/f'{self.sequence:06d}.json.gz'
                    if path.exists():raise FatalAPIError('API record already exists')
                    with gzip.open(path,'xt',encoding='utf-8') as f:json.dump(record,f,ensure_ascii=False)
                    self.usage_snapshot()
            if wait:time.sleep(wait)
        raise FatalAPIError('No completed response after bounded attempts')
