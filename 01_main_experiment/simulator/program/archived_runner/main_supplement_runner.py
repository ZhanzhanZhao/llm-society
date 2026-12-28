import os,sys,json,time,subprocess,threading,traceback,fcntl
from pathlib import Path
from collections import defaultdict
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
BASE=Path(__file__).resolve().parent.parent
ROOT=BASE/'outputs/main_supplement_runs'
PRIVATE=BASE/'work/main_supplement_runtime';PRIVATE.mkdir(exist_ok=True)
SOURCE=BASE/'work/main_supplement_source'
PLAN=json.loads((ROOT/'run_plan.json').read_text())
PYTHON=sys.executable

def atomic(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def identity(t):return f"{t['model']}_seed{t['seed']}_{t['condition']}"
def run_dir(t):return ROOT/f"seed{t['seed']}"/t['model']/f"{t['condition']}_var0.7"
def worker(idx):
 t=PLAN['tasks'][idx];name=identity(t);progress=PRIVATE/f'{name}.json'
 # Hold an identity lease before any progress write, replay, API call or output mutation.
 lease_dir=PRIVATE/'worker_leases';lease_dir.mkdir(exist_ok=True)
 identity_lease=(lease_dir/f'{name}.lock').open('a+')
 try:fcntl.flock(identity_lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('DUPLICATE_WORKER_REJECTED: '+name)
 identity_lease.seek(0);identity_lease.truncate();identity_lease.write(str(os.getpid()));identity_lease.flush()
 if t.get('cancelled') or t['model'] in PLAN.get('cancelled_models',[]):
  atomic(progress,{'status':'cancelled','updated':time.time(),'requests':0});raise SystemExit('MODEL_CANCELLED_BY_USER')
 atomic(progress,{'status':'starting','updated':time.time(),'requests':0})
 sys.path.insert(0,str(SOURCE));os.environ['MPLCONFIGDIR']=str(BASE/'work/main_mplconfig');os.environ['MPLBACKEND']='Agg'
 import yaml,constant
 from openai import OpenAI
 from src.simulation.engine import SchellingSimulation
 credentials=json.loads((BASE/'work/main_supplement_credentials.json').read_text());route='glm' if t['model']=='glm-4.7' else 'luna' if t['model']=='gpt-5.6-luna' else 'claude' if t['model'].startswith('claude-') else 'relay';cred=credentials[route]
 constant.BASE_URL_MAP['shubiaobiao']=cred['base_url']
 conf=yaml.safe_load((SOURCE/'config.yaml').read_text());assert conf['simulation']['max_steps']==5
 conf['simulation'].update(experiment_mode='original',gsd_level=1,random_seed=t['seed'],visibility='all',max_workers=1)
 directory=run_dir(t)
 marker_dir=ROOT/'five_round_completed';marker_dir.mkdir(exist_ok=True)
 marker=marker_dir/f'{name}.json'
 if marker.exists():
  old=json.loads(marker.read_text());atomic(progress,{'status':'completed','updated':time.time(),'record':old['record'],'max_steps':5});return
 state_path=directory/'simulation_state.json'
 if (directory/'trajectories').exists() and any((directory/'trajectories').glob('R*.json')) and not state_path.exists():raise RuntimeError('Partial run exists: preserve live process; do not repeat decisions automatically')
 sim=SchellingSimulation(conf,t['model'],'shubiaobiao',cred['api_key'],t['condition']=='with_bbs','var0.7',t['seed'],ROOT/f"seed{t['seed']}",visibility='all')
 sim.llm.client=OpenAI(api_key=cred['api_key'],base_url=cred['base_url'],timeout=120,max_retries=0)
 sim.llm.model_token_param_map[t['model']]='max_tokens'
 create=sim.llm.client.chat.completions.create;requests=0
 audit_dir=ROOT/'api_audit';audit_dir.mkdir(exist_ok=True)
 def audited(**kwargs):
  nonlocal requests
  assert kwargs.get('temperature')==0
  requests+=1;started=time.time();atomic(progress,{'status':'requesting','updated':started,'requests':requests})
  try:
   result=create(**kwargs)
   with (audit_dir/f'{name}.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'request':kwargs,'response':result.model_dump(mode='json')},ensure_ascii=False)+'\n')
   atomic(progress,{'status':'running','updated':time.time(),'requests':requests,'last_latency_seconds':time.time()-started})
   return result
  except Exception as exc:
   error=str(exc).replace(cred['api_key'],'[REDACTED]');status=getattr(exc,'status_code',None)
   atomic(progress,{'status':'retrying','updated':time.time(),'requests':requests,'last_error':error[:700],'http_status':status})
   # Permanent channel/credential/temperature errors stop this model, retaining other models.
   if status in (401,402,403,404) or (status==400 and any(x in error.lower() for x in ['temperature','model_not_found','no deployment node','quota','balance','credit'])):
    raise SystemExit('API_BLOCKED: '+error[:700])
   raise
 sim.llm.client.chat.completions.create=audited
 replay_file=BASE/'work/main_supplement_replay'/f'{name}.json'
 if replay_file.exists() and not state_path.exists():
  replay=json.loads(replay_file.read_text());saved_decisions=list(replay['decisions']);generate_original=sim.llm.generate
  def replay_generate(*args,**kwargs):
   if saved_decisions:
    return json.dumps(saved_decisions.pop(0),ensure_ascii=False)
   # Prove that native reconstruction reproduced every saved record exactly
   # before making the first new API call.
   if replay.get('status') != 'verified':
    actual={f.stem:json.loads(f.read_text()) for f in (directory/'trajectories').glob('R*.json')}
    assert actual==replay['trajectory_data'], 'Replayed records differ; stop before API call'
    replay['status']='verified';replay['verified_epoch']=time.time();replay_file.write_text(json.dumps(replay,ensure_ascii=False,indent=2)+'\n')
   return generate_original(*args,**kwargs)
  sim.llm.generate=replay_generate
 sim.load_agents(BASE/'outputs/main_experiment_supplement_review/initial_agents_reference.json')
 try:
  start_step=0
  if state_path.exists():
   # Resume only a fully committed epoch; never replay a partial epoch.
   histories=[json.loads(f.read_text())['migration_history'] for f in (directory/'trajectories').glob('R*.json')]
   assert len(histories)==225 and len({h[-1]['step'] for h in histories})==1
   start_step=sim.restore_from_disk()
  path,conv=sim.run(start_step=start_step)
  atomic(progress,{'status':'simulation_completed','updated':time.time(),'requests':requests})
  from src.analysis.visualizer import generate_report_and_plots
  report_dir=ROOT/'reports';report_dir.mkdir(exist_ok=True)
  rec={'label':f"{t['model']} ({t['condition']}, Var 0.7, gsd1, seed{t['seed']})",'path':str(path),'convergence_step':conv,'seed':t['seed'],'gsd_level':1}
  generate_report_and_plots([rec],conf,str(report_dir/f'{name}.md'))
  atomic(marker,{'record':rec,'max_steps':5,'completed_epoch':time.time()})
  atomic(progress,{'status':'completed','updated':time.time(),'requests':requests,'record':rec,'max_steps':5})
 except BaseException as exc:
  atomic(progress,{'status':'blocked' if isinstance(exc,SystemExit) else 'failed','updated':time.time(),'requests':requests,'last_error':str(exc)[:700]});raise

def coordinator():
 lock=(PRIVATE/'coordinator.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);lock.write(str(os.getpid()));lock.flush()
 started=time.time();atomic(ROOT/'launch.json',{'started_epoch':started,'pid':os.getpid(),'runs':96,'max_steps':5,'temperature':0,'gsd':1,'status_url':None})
 class Handler(SimpleHTTPRequestHandler):
  def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(ROOT),**kwargs)
  def log_message(self,*args):pass
 server=ThreadingHTTPServer(('127.0.0.1',8768),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
 queues=defaultdict(list)
 for idx,t in enumerate(PLAN['tasks']):
  if not t.get('cancelled'):queues[t['model']].append(idx)
 active={};done={};paused={}
 while True:
  for model,q in queues.items():
   if model in active or model in paused or not q:continue
   idx=q.pop(0);name=identity(PLAN['tasks'][idx]);log=(PRIVATE/f'{name}.log').open('a');proc=subprocess.Popen([PYTHON,'-u',__file__,'worker',str(idx)],cwd=BASE,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy());active[model]=(idx,proc,log)
  for model,(idx,proc,log) in list(active.items()):
   rc=proc.poll()
   if rc is not None:
    log.close();p=PRIVATE/f'{identity(PLAN["tasks"][idx])}.json';data=json.loads(p.read_text()) if p.exists() else {'status':'failed','last_error':'worker exited before writing progress'}
    if rc==0:done[idx]=data
    else:paused[model]=data
    del active[model]
  rows=[];decisions=0
  for model in queues:
   model_tasks=[(i,t) for i,t in enumerate(PLAN['tasks']) if t['model']==model];completed=sum(i in done for i,t in model_tasks);n=completed*450;info={'status':'queued'};current=None
   if model in active:
    idx,proc,log=active[model];current=PLAN['tasks'][idx];p=PRIVATE/f'{identity(current)}.json'
    try:info=json.loads(p.read_text())
    except (FileNotFoundError,json.JSONDecodeError):info={'status':'starting'}
    for f in (run_dir(current)/'trajectories').glob('R*.json'):
     try:n+=len(json.loads(f.read_text())['migration_history'])
     except (OSError,json.JSONDecodeError):pass
   elif model in paused:info=paused[model]
   elif completed==len(model_tasks):info={'status':'completed'}
   decisions+=n;rows.append({'model':model,'completed_runs':completed,'total_runs':len(model_tasks),'saved_decisions':n,'current_seed':current['seed'] if current else None,'condition':current['condition'] if current else None,**info})
  status={'updated':time.time(),'started':started,'elapsed_seconds':round(time.time()-started),'total_runs':96,'completed_runs':len(done),'saved_decisions':decisions,'planned_decisions_max':108000,'max_steps':5,'temperature':0,'gsd':1,'models':rows}
  atomic(ROOT/'status.json',status)
  if len(done)==96:
   sys.path.insert(0,str(SOURCE));import yaml
   from src.analysis.visualizer import generate_report_and_plots
   conf=yaml.safe_load((SOURCE/'config.yaml').read_text());generate_report_and_plots([done[i]['record'] for i in sorted(done)],conf,str(ROOT/'Summary_Report.md'))
   status['all_completed']=True;atomic(ROOT/'status.json',status)
   # Keep the local progress page available after completion.
   while True:time.sleep(60)
  time.sleep(10)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='worker':worker(int(sys.argv[2]))
 else:coordinator()
