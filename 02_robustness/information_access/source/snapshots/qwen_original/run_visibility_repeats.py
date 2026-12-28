"""Repeat the frozen GSD1 protocol; validate and reuse completed seed42 runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import run_visibility as V

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'results/visibility_repeats_gsd1_20261020'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def normalized(d):return {k.replace('\\','/'):v for k,v in d.items()}


def prepare(args):
    args.output=args.output.resolve()
    plan=V.prepare(args)
    previous=read(args.reuse_root/'run_plan.json')
    for key in ('protocol','model','api_model','population','num_blocks','capacity','initial_density',
                'initial_sha256','max_steps','stop_condition','gsd_level','board_rule','information_rule','movement'):
        if plan[key]!=previous[key]:raise ValueError('Reuse protocol differs: '+key)
    if normalized(plan['source_sha256'])!=normalized(previous['source_sha256']):
        raise ValueError('Runtime source differs from the completed experiment')
    reused=[]
    for old_job in previous['jobs']:
        jobs=[j for j in plan['jobs'] if all(j[k]==old_job[k] for k in ('seed','visibility','board'))]
        if not jobs:continue
        job=jobs[0];source=args.reuse_root/old_job['path'];target=args.output/job['path']
        state=read(source/'simulation_state.json')
        if state['n_failed_decisions'] or state['experiment_mode']!='original' or state['gsd_level']!=1:
            raise ValueError('Only complete valid original GSD1 societies may be reused')
        if state['visibility']!=job['visibility']:raise ValueError('Reuse visibility mismatch')
        agents=read(source/'agents_init.json')
        if hashlib.sha256(json.dumps(agents,sort_keys=True).encode()).hexdigest()!=plan['initial_sha256']:
            raise ValueError('Reuse residents differ')
        rounds=state['last_completed_step']+1
        if len(list((source/'calls').glob('*.json')))!=rounds*plan['population']:
            raise ValueError('Reuse calls incomplete')
        trajectories=list((source/'trajectories').glob('R*.json'))
        if len(trajectories)!=plan['population']:raise ValueError('Reuse trajectories incomplete')
        for p in trajectories:
            if sorted(r['step'] for r in read(p)['migration_history'])!=list(range(rounds)):
                raise ValueError('Reuse trajectory rounds differ')
        for p in source.rglob('*'):
            if p.is_symlink():raise ValueError('Symlinks are not accepted as archived results')
            if not p.is_file():continue
            dest=target/p.relative_to(source)
            if dest.exists():
                if dest.name=='agents_init.json' and read(dest)==agents:continue
                if digest(dest)!=digest(p):raise ValueError('Existing result differs: '+str(dest))
            else:
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
        reused.append(dict(seed=job['seed'],visibility=job['visibility'],board=job['board'],
            path=job['path'],source=str(source.resolve()),state_sha256=digest(source/'simulation_state.json'),
            decisions=rounds*plan['population']))
    if len(reused)!=4:raise ValueError('Expected the four previously completed societies')
    manifest=dict(protocol='gsd1_order_repetition_v1',seeds=plan['seeds'],fresh_order_seeds=[43,44,45,46],
        planned_societies=len(plan['jobs']),reused=reused,new_societies=len(plan['jobs'])-len(reused),
        new_decision_upper_bound=(len(plan['jobs'])-len(reused))*plan['population']*plan['max_steps'],
        workers=args.workers,gsd_level=1,temperature=0,initial_layouts=1,
        initial_populations=[26,18,28,39,16,16,39,30,13],
        changed_factor='Within-round decision order only: random.Random(seed + round).shuffle(residents).',
        scope='Five order seeds on one fixed layout; not five independent initial layouts. No prompt or board tuning.',
        reporting='All 5 seeds and the 4 new order seeds are reported separately; failed results remain visible.',
        wrapper_sha256=digest(Path(__file__)))
    path=args.output/'repeat_manifest.json'
    if path.exists() and read(path)!=manifest:raise ValueError('Existing repeat manifest differs')
    V.write(path,manifest)
    return plan,manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--reuse-root',type=Path,default=ROOT/'results/minimal_visibility_20261019')
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--prepare-only',action='store_true',help='Prepare and copy valid prior results; no API calls.')
    args=p.parse_args()
    args.model='qwen3-8b';args.seeds=[42,43,44,45,46];args.visibilities=['all','neighborhood','own']
    args.max_steps=12;args.stop_condition='convergence';args.smoke=False
    if args.workers<1:p.error('workers must be positive')
    plan,manifest=prepare(args)
    print(json.dumps(dict(status='prepared',societies=len(plan['jobs']),reused=len(manifest['reused']),
        new_societies=manifest['new_societies'],output=str(args.output))),flush=True)
    if args.prepare_only:return
    command=[sys.executable,str(ROOT/'run_visibility.py'),'--output',str(args.output),
        '--seeds',*map(str,args.seeds),'--visibilities',*args.visibilities,'--workers',str(args.workers),
        '--max-steps','12','--stop-condition','convergence']
    raise SystemExit(subprocess.call(command,cwd=ROOT))


if __name__=='__main__':main()
