#!/usr/bin/env python3
"""Summarize the archived 276-neuron CSV without loading feature tensors."""
import argparse
import csv
import json
import math
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--bundle-root',type=Path,default=Path(__file__).resolve().parents[1])
parser.add_argument('--out-dir',type=Path)
args=parser.parse_args()
rows=list(csv.DictReader((args.bundle_root/'results/transfer/results.csv').open()))
selected=[r for r in rows if r['model_type']=='schelling_support']
assert len(selected)==1
selected=selected[0]
random=[r for r in rows if r['model_type']=='random_support']
metrics=[]
for key in ['r2','pearson','explained_var','mse','mae']:
    values=[float(r[key]) for r in random if math.isfinite(float(r[key]))]
    value=float(selected[key]);higher=key in ['r2','pearson','explained_var']
    metrics.append({'metric':key,'selected':value,'best_random':max(values) if higher else min(values),'finite_random':len(values),'random_at_least_as_good':sum(x>=value if higher else x<=value for x in values)})
out=args.out_dir or args.bundle_root/'results/derived'
out.mkdir(parents=True,exist_ok=True)
for suffix in ['json','csv']:
    if (out/f'transfer_summary.{suffix}').exists():raise SystemExit('Choose a fresh --out-dir')
report={'checkpoint':selected['schelling_model'],'support_size':int(selected['support_size']),'n_random':len(random),'metrics':metrics}
(out/'transfer_summary.json').write_text(json.dumps(report,indent=2)+'\n')
with (out/'transfer_summary.csv').open('w',newline='') as handle:
    writer=csv.DictWriter(handle,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
print(json.dumps(report))
