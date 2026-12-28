"""Reproduce the protocol's training seeds, complete evaluations, audit and report."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def command(script,args,log):
    log.parent.mkdir(exist_ok=True,parents=True)
    env=os.environ.copy()
    # train/evaluate set Torch thread counts after import. Avoid forcing the
    # OpenMP environment before import on sandboxed macOS runtimes.
    env.update(MPLCONFIGDIR=str(HERE/'.matplotlib-cache'))
    with log.open('w') as stream:
        subprocess.run([sys.executable,str(HERE/script),*args],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)


def training(seed):
    def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    folder=HERE/'results'/f'seed{seed}'
    complete=folder/'complete.json'
    protocol=json.loads((HERE/'protocol.json').read_text())
    if complete.exists():
        record=json.loads(complete.read_text())
        cfg=json.loads((folder/'configuration.json').read_text())
        if (record['episodes']!=protocol['training']['episodes'] or cfg['protocol']!=protocol['training']
            or any(cfg['source_sha256'][n]!=sha(HERE/n) for n in ['core.py','train.py'])):
            raise RuntimeError(f'Seed{seed} has incompatible existing results; move them to a clearly labelled development directory first.')
        print(f'Reusing completed training seed{seed}',flush=True)
        return
    command('train.py',['--seed',str(seed)],folder/'training_stdout.log')
    print(f'Completed training seed{seed}',flush=True)


def evaluation(seed):
    name='controls' if seed is None else f'seed{seed}'
    args=['--controls'] if seed is None else ['--seed',str(seed)]
    command('evaluate.py',args,HERE/'results'/name/'evaluation_stdout.log')
    print(f'Completed evaluation {name}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--phase',choices=['all','train','evaluate','report'],default='all')
    args=parser.parse_args()
    if not 1<=args.workers<=4:raise ValueError('Use1..4 workers')
    start=time.monotonic()
    seeds=json.loads((HERE/'protocol.json').read_text())['training_seeds']
    if args.phase in ['all','train']:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(training,s) for s in seeds]):future.result()
    if args.phase in ['all','evaluate']:
        with ThreadPoolExecutor(max_workers=min(args.workers,2)) as pool:
            for future in as_completed([pool.submit(evaluation,s) for s in [*seeds,None]]):future.result()
    if args.phase in ['all','report']:
        command('validation_controls.py',[],HERE/'validation_controls_stdout.log')
        command('analyze.py',[],HERE/'analysis_stdout.log')
        print('Completed raw replay audit, benchmark_results.json, figures and report.html',flush=True)
    print(f'Finished {args.phase} in {time.monotonic()-start:.1f}s',flush=True)


if __name__=='__main__':main()
