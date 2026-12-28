"""Isolated GSD0 execution; unchanged native simulation, private incomplete staging."""
import os,sys,json,time,subprocess,fcntl,random,shutil,base64,hashlib,traceback
from pathlib import Path
from datetime import datetime
BASE=Path(__file__).resolve().parent.parent
ROOT=BASE/'outputs/gsd0_experiment_runs';PRIVATE=BASE/'work/gsd0_runtime';SOURCE=BASE/'work/gsd0_source'
PLAN=json.loads((ROOT/'run_plan.json').read_text());HIST=json.loads((ROOT/'historical_valid_runs.json').read_text())
def read(p,default=None):
 try:return json.loads(p.read_text())
 except (OSError,json.JSONDecodeError):return {} if default is None else default
def atomic(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def name(t):return f"{t['model']}_seed{t['seed']}_{t['condition']}"
def native_relative(t):return Path(f"seed{t['seed']}")/t['model']/f"{t['condition']}_var0.7_gsd0"
def staged(t):return PRIVATE/'staging'/name(t)/native_relative(t)
def marker(t):return ROOT/'completed'/f'{name(t)}.json'
def trajectories(d):return {p.stem:read(p) for p in (d/'trajectories').glob('R*.json')}
def count(d):return sum(len(r.get('migration_history',[])) for r in trajectories(d).values())
def verify_source():
 expected=read(ROOT/'source_snapshot_hashes.json')
 for path,digest in expected.items():assert hashlib.sha256((SOURCE/path).read_bytes()).hexdigest()==digest,path

def prepare_replay(t):
 d=staged(t);data=trajectories(d)
 if not data:
  if d.exists():shutil.rmtree(d)
  return
 records={(r['step'],aid):r for aid,v in data.items() for r in v['migration_history']};ordered=[]
 for step in range(5):
  ids=[f'R{i}' for i in range(225)];random.Random(t['seed']+step).shuffle(ids)
  for aid in ids:
   if (step,aid) not in records:break
   ordered.append(records[(step,aid)])
  else:continue
  break
 assert len(ordered)==len(records),'Incomplete data is not a sequential native prefix'
 atomic(PRIVATE/'replay'/f'{name(t)}.json',{'trajectory_data':data,'decisions':[{'thinking':r['thinking'],'move_to_block':r['attempted_block']} for r in ordered]})
 archive=PRIVATE/'archives'/f'{name(t)}_{time.time_ns()}';archive.parent.mkdir(exist_ok=True);shutil.move(str(d),str(archive))

def validate(t,d,conf):
 data=trajectories(d);assert set(data)=={f'R{i}' for i in range(225)}
 lengths={len(v['migration_history']) for v in data.values()};assert len(lengths)==1
 rounds=lengths.pop();assert 1<=rounds<=conf['simulation']['max_steps']
 for aid,v in data.items():
  h=v['migration_history'];assert [r['step'] for r in h]==list(range(rounds))
  assert all(isinstance(r['thinking'],str) for r in h)
 state=read(d/'simulation_state.json');assert state['gsd_level']==0 and state['random_seed']==t['seed'] and state['experiment_mode']=='original'
 actions=read(d/'action_counts_with_steps.json',[]);assert len(actions)==rounds
 for r in actions:assert sum(r['counts'].values())==225
 assert len(read(d/'step_log.json',[]))==rounds
 return rounds

def worker(idx):
 t=PLAN['tasks'][idx];n=name(t);p=PRIVATE/f'{n}.json';requests=0
 atomic(p,{'status':'starting','updated':time.time(),'requests':0})
 try:
  verify_source();sys.path.insert(0,str(SOURCE))
  import yaml,constant
  from openai import OpenAI
  from src.simulation.engine import SchellingSimulation
  creds=read(PRIVATE/'credentials.json');route='glm' if t['model']=='glm-4.7' else 'luna' if t['model']=='gpt-5.6-luna' else 'claude' if t['model'].startswith('claude-') else 'relay';cred=creds[route]
  constant.BASE_URL_MAP['shubiaobiao']=cred['base_url']
  conf=yaml.safe_load((SOURCE/'config.yaml').read_text());conf['simulation'].update(experiment_mode='original',gsd_level=0,random_seed=t['seed'],visibility='all',max_workers=1)
  assert conf['simulation']['max_steps']==5 and conf['simulation']['stop_condition']=='convergence'
  parent=PRIVATE/'staging'/n/f"seed{t['seed']}"
  sim=SchellingSimulation(conf,t['model'],'shubiaobiao',cred['api_key'],t['condition']=='with_bbs','var0.7',t['seed'],parent,visibility='all')
  sim.llm.client=OpenAI(api_key=cred['api_key'],base_url=cred['base_url'],timeout=120,max_retries=0);sim.llm.model_token_param_map[t['model']]='max_tokens'
  raw_create=sim.llm.client.chat.completions.with_raw_response.create
  audit=PRIVATE/'api_staging'/f'{n}.jsonl';audit.parent.mkdir(exist_ok=True)
  def audited(**kwargs):
   nonlocal requests
   assert kwargs.get('temperature')==0
   requests+=1;start=time.time();atomic(p,{'status':'requesting','updated':start,'requests':requests})
   entry={'started_epoch':start,'model':t['model'],'seed':t['seed'],'condition':t['condition'],'gsd_level':0,'base_url':cred['base_url'],'request':kwargs}
   try:
    raw=raw_create(**kwargs);http=raw.http_response
    entry.update(http_status=http.status_code,response_headers=dict(http.headers),response_body_base64=base64.b64encode(http.content).decode(),response_text=http.text)
    # Save complete response BEFORE parsing; unknown provider fields remain in raw text/bytes.
    with audit.open('a') as f:f.write(json.dumps({**entry,'completed_epoch':time.time()},ensure_ascii=False)+'\n')
    result=raw.parse();atomic(p,{'status':'running','updated':time.time(),'requests':requests,'last_latency_seconds':time.time()-start});return result
   except Exception as exc:
    error=str(exc).replace(cred['api_key'],'[REDACTED]');status=getattr(exc,'status_code',None);http=getattr(exc,'response',None)
    if http is not None:entry.update(http_status=http.status_code,response_headers=dict(http.headers),response_body_base64=base64.b64encode(http.content).decode(),response_text=http.text)
    entry.update(error=error,completed_epoch=time.time())
    with audit.open('a') as f:f.write(json.dumps(entry,ensure_ascii=False)+'\n')
    atomic(p,{'status':'retrying','updated':time.time(),'requests':requests,'last_error':error[:700],'http_status':status})
    if status in (401,402,403,404) or (status==400 and any(s in error.lower() for s in ['temperature','model_not_found','deployment','quota','balance','credit'])):raise SystemExit('API_BLOCKED: '+error[:700])
    raise
  sim.llm.client.chat.completions.create=audited
  replay=read(PRIVATE/'replay'/f'{n}.json');saved=list(replay.get('decisions',[]));original=sim.llm.generate;verified=not bool(replay)
  def generated(*args,**kwargs):
   nonlocal verified
   if saved:return json.dumps(saved.pop(0),ensure_ascii=False)
   if not verified:
    assert trajectories(staged(t))==replay['trajectory_data'],'Replay mismatch: no new API call allowed'
    verified=True
   return original(*args,**kwargs)
  sim.llm.generate=generated
  sim.load_agents(BASE/'outputs/gsd0_experiment_review/initial_agents_reference.json')
  path,conv=sim.run(start_step=0);d=Path(path);rounds=validate(t,d,conf)
  atomic(p,{'status':'generating_report','updated':time.time(),'requests':requests,'saved_decisions':rounds*225})
  from src.analysis.visualizer import generate_report_and_plots
  rec={'label':f"{t['model']} ({t['condition']}, Var 0.7, gsd0, seed{t['seed']})",'path':str(d),'convergence_step':conv,'seed':t['seed'],'gsd_level':0}
  generate_report_and_plots([rec],conf,str(d/'Summary_Report.md'))
  validate(t,d,conf)
  dest=ROOT/native_relative(t);dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists()
  (ROOT/'api_responses').mkdir(exist_ok=True);shutil.copy2(audit,ROOT/'api_responses'/audit.name)
  d.rename(dest);rec['path']=str(dest)
  completed={'record':rec,'rounds':rounds,'decisions':rounds*225,'temperature':0,'gsd_level':0,'max_steps':5,'validated':True,'completed_epoch':time.time(),'api_response_file':str(ROOT/'api_responses'/audit.name)}
  atomic(marker(t),completed);atomic(p,{'status':'completed','updated':time.time(),'requests':requests,**completed})
 except BaseException as exc:
  atomic(p,{'status':'blocked' if isinstance(exc,SystemExit) else 'failed','updated':time.time(),'requests':requests,'last_error':str(exc)[:700]});raise

def coordinator():
 lock=(PRIVATE/'coordinator.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);lock.write(str(os.getpid()));lock.flush();verify_source()
 start=time.time();atomic(ROOT/'launch.json',{'started_epoch':start,'pid':os.getpid(),'new_runs':50,'historical_runs':16,'target_valid_runs':66,'gsd_level':0,'temperature':0,'max_steps':5,'max_parallel_runs':5})
 tasks=PLAN['tasks'];active={};retry_at={};last_check=start;cursor=0
 while True:
  now=time.time()
  for idx,(proc,log) in list(active.items()):
   status=read(PRIVATE/f'{name(tasks[idx])}.json');rc=proc.poll()
   # Report rendering is local, and is not an API outage.
   if rc is None and now-last_check>=180 and status.get('status') not in ('generating_report',) and now-status.get('updated',now)>180:
    proc.terminate()
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
    rc=proc.returncode
   if rc is not None:
    log.close();del active[idx]
    if not marker(tasks[idx]).exists():
     retry_at[idx]=now+180
     try:prepare_replay(tasks[idx])
     except Exception as exc:
      retry_at[idx]=float('inf');atomic(PRIVATE/f'{name(tasks[idx])}.json',{'status':'blocked_replay_validation','updated':now,'last_error':str(exc)})
  if now-last_check>=180:last_check=now
  running_models={tasks[i]['model'] for i in active}
  # Rotate model priority so all models receive slots; never run two seeds of the same model concurrently.
  candidates=list(range(cursor,len(tasks)))+list(range(cursor))
  for idx in candidates:
   t=tasks[idx]
   if len(active)>=5:break
   if marker(t).exists() or idx in active or t['model'] in running_models or now<retry_at.get(idx,0):continue
   # Keep tasks sequential per model; failed earlier tasks do not prevent other models.
   earlier=[i for i in range(idx) if tasks[i]['model']==t['model'] and not marker(tasks[i]).exists()]
   if earlier:continue
   log=(PRIVATE/f'{name(t)}.log').open('a');proc=subprocess.Popen([sys.executable,'-u',__file__,'worker',str(idx)],cwd=BASE,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
   active[idx]=(proc,log);running_models.add(t['model']);cursor=(idx+1)%len(tasks)
  done=[(t,read(marker(t))) for t in tasks if marker(t).exists()];rows=[]
  for model in [m['model'] for m in PLAN['models']]:
   counts={c:sum(h['model']==model and h['condition']==c for h in HIST)+sum(t['model']==model and t['condition']==c for t,r in done) for c in ['no_bbs','with_bbs']}
   ids=[i for i in active if tasks[i]['model']==model];idx=ids[0] if ids else None;current=tasks[idx] if idx is not None else None
   status=read(PRIVATE/f'{name(current)}.json') if current else {}
   if not status:
    failed=[t for t in tasks if t['model']==model and name(t) and read(PRIVATE/f'{name(t)}.json').get('status') in ('blocked','failed','blocked_replay_validation') and not marker(t).exists()]
    status=read(PRIVATE/f'{name(failed[0])}.json') if failed else {'status':'completed' if all(v==3 for v in counts.values()) else 'queued'}
   rows.append({'model':model,**counts,'seed':current['seed'] if current else None,'condition':current['condition'] if current else None,'saved_decisions_in_staging':count(staged(current)) if current else 0,**status})
  status={'updated_epoch':now,'elapsed_seconds':int(now-start),'new_completed':len(done),'historical_valid':16,'total_valid':16+len(done),'target':66,'active_workers':len(active),'gsd_level':0,'temperature':0,'models':rows}
  atomic(ROOT/'status.json',status)
  lines=['# GSD=0 独立实验进度','',f"更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",'',f"有效实验 **{16+len(done)}/66**（历史16；新增{len(done)}/50）；并行{len(active)}/5。",'', '温度=0；GSD=0；方差0.7；最多5轮，按主程序原生收敛条件提前结束。','', '| 模型 | 无留言板 n/3 | 有留言板 n/3 | 当前 seed / 条件 | 暂存决策 | 状态 |','|---|---:|---:|---|---:|---|']
  for r in rows:lines.append(f"| {r['model']} | {r['no_bbs']}/3 | {r['with_bbs']}/3 | {r['seed'] or '—'} / {r['condition'] or '—'} | {r['saved_decisions_in_staging']} | {r['status']} |")
  lines+=['','只有完整、通过校验的实验计入 n 并发布到本目录。未完成/失败数据仅在独立 GSD=0 工作暂存区保存。','', '新增有效实验的完整 API 返回保存在 `api_responses/`：原始响应文本、字节、状态、响应头、请求及时间；保留返回的 thinking/reasoning 字段。','', '历史16次的原始 API 返回和温度证据不完整；按已审核方案保留并明确标注，无法补造。','', 'GSD=1 的代码、结果、进度及进程独立，不写入本目录。']
  for r in rows:
   if r.get('last_error'):lines+=['',f"{r['model']}：{r['last_error'][:350]}"]
  content='\n'.join(lines)+'\n';tmp=ROOT/'progress.tmp';tmp.write_text(content);tmp.replace(ROOT/'progress.md')
  (BASE/'outputs/gsd0_experiment_review/progress.md').write_text(content)
  if len(done)==50:return
  time.sleep(10)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='worker':worker(int(sys.argv[2]))
 else:coordinator()
