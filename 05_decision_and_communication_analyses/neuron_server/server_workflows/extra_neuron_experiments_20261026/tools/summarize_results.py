#!/usr/bin/env python3
"""Summarize archived extra-route results; no model loading or generation."""
import argparse
import csv
import json
import math
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
parser.add_argument('--out-dir',type=Path)
args=parser.parse_args()
root=args.root;out=args.out_dir or root/'results/summary'
out.mkdir(parents=True,exist_ok=True)
for name in ['transfer_summary.csv','static_alpha_summary.csv','route_status.json']:
    if (out/name).exists():raise SystemExit('Choose a fresh --out-dir: '+str(out/name))
transfer=[]
for filename,route in [('move_social_200_10_1e-5.csv','move'),('move_answer_1e-5.csv','move_answer'),('persona_1e-5.csv','persona')]:
    rows=list(csv.DictReader((root/'cross_task/results'/filename).open()))
    selected=[r for r in rows if r['model_type']=='schelling_support']
    assert len(selected)==1
    selected=selected[0]
    peers=[r for r in rows if r['model_type']=='random_support']
    for metric in ['r2','pearson','explained_var','mse','mae']:
        value=float(selected[metric]);values=[float(r[metric]) for r in peers if math.isfinite(float(r[metric]))]
        higher=metric in ['r2','pearson','explained_var']
        transfer.append({'route':route,'neurons':int(selected['support_size']),'metric':metric,'selected':value,'best_random':max(values) if higher else min(values),'n_random':len(peers),'random_at_least_as_good':sum(x>=value if higher else x<=value for x in values)})
with (out/'transfer_summary.csv').open('w',newline='') as handle:
    writer=csv.DictWriter(handle,fieldnames=list(transfer[0]));writer.writeheader();writer.writerows(transfer)
alpha=[]
for route in ['move','move_answer','persona']:
    filename='alpha_1000_eval_'+route+'_10_qwen3.csv'
    for row in csv.DictReader((root/'results/persona_move/static_alpha'/filename).open()):
        alpha.append({'route':route,**row})
with (out/'static_alpha_summary.csv').open('w',newline='') as handle:
    writer=csv.DictWriter(handle,fieldnames=list(alpha[0]));writer.writeheader();writer.writerows(alpha)
causal=json.loads((root/'new_neurons/cett_v2/reports/causal_report.json').read_text())
a1=json.loads((root/'results/new_neurons_runs/a1_causal_p3/causal_summary.json').read_text())
status={'cett_v2':{'gate':'P4','passed':causal['passed'],'downstream_decision':causal['downstream_decision'],'source':'new_neurons/cett_v2/reports/final_decision.md'},'a1_attribution_causal':{'decision':a1['decision'],'source':'new_neurons/docs/A1_causal_p3.md'},'a2_residual':{'documented_decision':'STOP_A2_causal_search_keep_probe_level','source':'new_neurons/docs/A2_design_and_results.md'},'frozen_readout':{'documented_pilot_result':'FAIL_unstable_across_seeds','source':'new_neurons/docs/schelling_pilot_42_44_analysis.md'},'format_pilots':{'status':'exploratory_behavioral_format_tests','source':'results/new_neurons_runs/json_pilot/'}}
(out/'route_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'transfer_metric_rows':len(transfer),'static_alpha_rows':len(alpha),'cett_v2_passed':causal['passed'],'out_dir':str(out)}))
