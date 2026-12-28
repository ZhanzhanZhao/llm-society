"""Single fresh native experiment; defaults to dry-run. Credentials via environment only."""
import argparse,json,os,sys,time,base64
from pathlib import Path
BASE=Path(__file__).resolve().parent
META=json.loads((BASE/'PACKAGE_METADATA.json').read_text())
def main():
 parser=argparse.ArgumentParser(description='Run native original-mode simulation with fixed packaged GSD treatment.')
 parser.add_argument('--model',required=True,choices=META['models']);parser.add_argument('--seed',type=int,required=True);parser.add_argument('--condition',choices=['no_bbs','with_bbs'],required=True);parser.add_argument('--base-url',default=os.environ.get('MODEL_BASE_URL'));parser.add_argument('--output',type=Path,default=BASE/'new_runs');parser.add_argument('--execute',action='store_true');args=parser.parse_args()
 plan={'model':args.model,'seed':args.seed,'condition':args.condition,'gsd_level':META['gsd_level'],'temperature':0,'max_steps':5,'stop_condition':'convergence','output':str(args.output.resolve())}
 if not args.execute:print(json.dumps({'dry_run':True,**plan},ensure_ascii=False,indent=2));return
 key=os.environ.get('MODEL_API_KEY')
 if not key or not args.base_url:raise SystemExit('Set MODEL_API_KEY and MODEL_BASE_URL first. Nothing has been sent.')
 sys.path.insert(0,str(BASE/'program/frozen_source'))
 import yaml,constant
 from openai import OpenAI
 from src.simulation.engine import SchellingSimulation
 conf=yaml.safe_load((BASE/'program/frozen_source/config.yaml').read_text());conf['simulation'].update(experiment_mode='original',gsd_level=META['gsd_level'],random_seed=args.seed,visibility='all',max_steps=5,max_workers=1,stop_condition='convergence');conf['analysis']['enable_llm_judge']=False
 tag=args.condition+'_var0.7'+('_gsd0' if META['gsd_level']==0 else '')
 dest=args.output/f'seed{args.seed}'/args.model/tag
 if dest.exists() and any(dest.iterdir()):raise SystemExit('Output already exists; choose a fresh --output. Existing data will not be overwritten.')
 constant.BASE_URL_MAP['shubiaobiao']=args.base_url
 sim=SchellingSimulation(conf,args.model,'shubiaobiao',key,args.condition=='with_bbs','var0.7',args.seed,args.output/f'seed{args.seed}',visibility='all');sim.llm.client=OpenAI(api_key=key,base_url=args.base_url,timeout=120,max_retries=0);sim.llm.model_token_param_map[args.model]='max_tokens'
 create=sim.llm.client.chat.completions.with_raw_response.create;audit=dest/'api_full_responses.jsonl'
 def audited(**kwargs):
  assert kwargs.get('temperature')==0
  start=time.time()
  try:
   raw=create(**kwargs);response=raw.http_response
   with audit.open('a') as f:f.write(json.dumps({'request':kwargs,'started_epoch':start,'completed_epoch':time.time(),'http_status':response.status_code,'response_text':response.text,'response_body_base64':base64.b64encode(response.content).decode()},ensure_ascii=False)+'\n')
   return raw.parse()
  except Exception as exc:
   status=getattr(exc,'status_code',None);error=str(exc).replace(key,'[REDACTED]')
   with audit.open('a') as f:f.write(json.dumps({'request':kwargs,'started_epoch':start,'completed_epoch':time.time(),'http_status':status,'error':error},ensure_ascii=False)+'\n')
   if status in (400,401,402,403,404):raise SystemExit('API rejected request: '+error)
   raise
 sim.llm.client.chat.completions.create=audited;sim.load_agents(BASE/'program/initial_agents_reference.json');path,conv=sim.run(start_step=0)
 from src.analysis.visualizer import generate_report_and_plots
 generate_report_and_plots([{'label':f'{args.model} ({args.condition}, gsd{META["gsd_level"]}, seed{args.seed})','path':str(path),'convergence_step':conv,'seed':args.seed,'gsd_level':META['gsd_level']}],conf,str(dest/'Summary_Report.md'))
 print('Completed:',dest)
if __name__=='__main__':main()
