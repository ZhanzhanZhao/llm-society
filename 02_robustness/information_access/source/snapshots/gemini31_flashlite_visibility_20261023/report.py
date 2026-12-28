"""Actual-model progress and audited metrics for the six fresh societies."""
from pathlib import Path
from datetime import datetime,timezone
from metrics import read,write,summarize
ROOT=Path(__file__).resolve().parent
def main():
    rows=[];path=ROOT/'results/run_plan.json'
    if path.exists():
        plan=read(path)
        for i,job in enumerate(plan['jobs']):
            folder=ROOT/'results'/job['path']
            progress=read(folder/'progress.json') if (folder/'progress.json').exists() else {'status':'queued'}
            row=dict(job,model='Gemini 3.1 Flash-Lite (High)',status=progress['status'],progress=progress)
            row['valid_decisions']=sum(read(f).get('valid') is True for f in (folder/'calls').glob('*.json'))
            row['usage']=read(folder/'api_usage.json') if (folder/'api_usage.json').exists() else {}
            audit=ROOT/'audits/results'/str(i)/'result.json'
            if audit.exists() and read(audit)['status']=='passed':
                row.update(summarize(folder,plan));row['status']='verified'
            rows.append(row)
    result=dict(updated_at=datetime.now(timezone.utc).isoformat(),model='Gemini 3.1 Flash-Lite (High)',api_model='gemini-3.1-flash-lite',
        planned=6,verified=sum(r['status']=='verified' for r in rows),valid_decisions=sum(r['valid_decisions'] for r in rows),
        estimated_cost_cny=sum(r['usage'].get('estimated_cost_cny',0) for r in rows),
        api_requests=sum(r['usage'].get('requests',0) for r in rows),
        server_status=read(ROOT/'status.json') if (ROOT/'status.json').exists() else {'status':'preparing'},rows=rows)
    write(ROOT/'report.json',result)
if __name__=='__main__':main()
