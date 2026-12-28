"""Frozen six-condition simulation with syntax-only response repairs."""
from pathlib import Path
import argparse,json,re,sys,time
from types import SimpleNamespace
from response_parser import parse_decision

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(add_help=False);p.add_argument('--offline',action='store_true')
args,rest=p.parse_known_args()
sys.path.insert(0,str(ROOT/'package'))
import run_visibility as V
import src.simulation.engine as E

class CheckedSimulation(V.RecordedSimulation):
    def __init__(self,*a,**k):
        super().__init__(*a,**k)
        self.llm.audit_dir=self.results_path/'api_records'
    def _robust_generate_and_parse(self,prompt,step,agent_id):
        target=self.results_path/'calls'/f's{step}_{agent_id}.json'
        if target.exists():raise RuntimeError('Decision call already exists')
        record=dict(step=step,agent_id=agent_id,prompt=prompt,started_at=V.now())
        V.write(target,record);start=time.monotonic()
        try:
            for attempt in range(6):
                V.write(self.results_path/'progress.json',dict(status='calling',step=step,agent_id=agent_id,updated_at=V.now()))
                response=self.llm.generate(prompt).strip()
                path=self.results_path/'parse_attempts'/f's{step}_{agent_id}_{attempt+1}.json'
                try:
                    decision,repairs=parse_decision(response,self.map.num_blocks)
                except ValueError as exc:
                    V.write(path,dict(valid=False,response=response,error=str(exc)));continue
                V.write(path,dict(valid=True,response=response,decision=decision,format_repairs=repairs))
                record.update(valid=True,response=response,decision=decision,format_repairs=repairs)
                if hasattr(self.llm,'sequence'):record['api_record']=f'{self.llm.sequence:06d}.json.gz'
                return decision,response
            raise E.FatalAPIError('Six responses contain no complete unambiguous decision')
        except Exception as exc:
            record.update(valid=False,error_type=type(exc).__name__);raise
        finally:
            record.update(ended_at=V.now(),elapsed_seconds=time.monotonic()-start);V.write(target,record)

V.RecordedSimulation=CheckedSimulation
if args.offline:
    class FakeLLM:
        def __init__(self,**kwargs):
            self.n_calls=self.prompt_tokens=self.completion_tokens=0
            self.client=SimpleNamespace(close=lambda:None)
        def generate(self,prompt):
            self.n_calls+=1
            ids=re.findall(r'- Option: Block ID (\d+) \(stay\)',prompt);assert len(ids)==1
            return json.dumps(dict(move_to_block=ids[0],thinking='[POST] Technical fixture.' if '--- Global Message Board' in prompt else 'Technical fixture.'))
    E.LLM=FakeLLM
sys.argv=[sys.argv[0],*rest]
V.main()
