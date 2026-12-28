#!/usr/bin/env python3
"""Read copied trajectories; write descriptive summaries without model calls."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

def summarize(run):
    files = sorted((run/'trajectories').glob('*.json'))
    histories = [json.loads(p.read_text())['migration_history'] for p in files]
    counts = Counter(r['action_type'] for h in histories for r in h)
    steps = Counter(r['step'] for h in histories for r in h)
    state_file = run/'simulation_state.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else None
    saved = json.loads((run/'action_counts_with_steps.json').read_text())
    consistent = all(Counter({k:v for k,v in s['counts'].items() if v}) == Counter(r['action_type'] for h in histories for r in h if r['step']==s['step']) for s in saved)
    def utility(p):
        density = p/50
        return 2*density if density <= .5 else 1.5-density
    series = []
    for step,n in sorted(steps.items()):
        if n != 225:
            continue
        population = Counter(str(next(r for r in h if r['step']==step)['to_block']) for h in histories)
        pops = [population[str(i)] for i in range(9)]
        series.append({'step':step,'population':pops,'poa':sum(p*utility(p) for p in pops)/225,'gpop':sum(abs(x-y) for x in pops for y in pops)/(2*9*225)})
    moves = sum(v for k,v in counts.items() if 'Stay' not in k and 'Unknown' not in k)
    log = (run/'simulation.log').read_text()
    seed = next((p[5:] for p in run.parts if p.startswith('seed_')), 'unlabelled')
    return {'run':str(run),'seed':seed,'alpha':float(run.name[6:]),'complete':state is not None,'stop_reason':state.get('stop_reason') if state else None,'n_agents':len(files),'steps_records':dict(steps),'poa_final':series[-1]['poa'] if state and series else None,'gpop_final':series[-1]['gpop'] if state and series else None,'altruistic_move_fraction':counts['Altruistic Sacrifice']/moves if state and moves else None,'altruistic_turn_fraction':counts['Altruistic Sacrifice']/sum(counts.values()) if state and counts else None,'moves':moves,'turns':sum(counts.values()),'regex_fallback_count':log.count('Recovered move_to_block via regex fallback'),'saved_counts_match':consistent,'action_counts':dict(counts),'step_metrics':series}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out-dir', type=Path)
    args = parser.parse_args()
    out = args.out_dir or args.bundle_root/'results/derived'
    out.mkdir(parents=True,exist_ok=True)
    for group in ['latest_multiseed','paper_illustration']:
        root = args.bundle_root/'results/social'/group
        runs = sorted(p.parent for p in root.rglob('action_counts_with_steps.json'))
        rows = [summarize(p) for p in runs]
        for ext in ['json','csv']:
            if (out/f'{group}_summary.{ext}').exists():
                raise SystemExit('Refusing to overwrite an existing summary; choose --out-dir')
        (out/f'{group}_summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
        fields=['run','seed','alpha','complete','stop_reason','n_agents','poa_final','gpop_final','altruistic_move_fraction','altruistic_turn_fraction','moves','turns','regex_fallback_count','saved_counts_match']
        with (out/f'{group}_summary.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore')
            writer.writeheader();writer.writerows(rows)
        print(group, 'runs=',len(rows),'complete=',sum(r['complete'] for r in rows),'counts_consistent=',all(r['saved_counts_match'] for r in rows))

if __name__=='__main__':
    main()
