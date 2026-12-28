"""Use the frozen engine; halt a society if the parser exhausts its attempts."""
import argparse
from pathlib import Path
import sys

p=argparse.ArgumentParser(add_help=False)
p.add_argument('--variant',required=True,choices=['paraphrase','reordered'])
p.add_argument('--offline',action='store_true')
args,rest=p.parse_known_args()
sys.path.insert(0,str(Path(__file__).resolve().parent/'packages'/args.variant))
import run_visibility as V

class CheckedSimulation(V.RecordedSimulation):
    def _robust_generate_and_parse(self,*a,**k):
        result=super()._robust_generate_and_parse(*a,**k)
        if result[0] is None: raise RuntimeError('Invalid response retained; this society is halted')
        return result

V.RecordedSimulation=CheckedSimulation
if args.offline:
    import json
    from types import SimpleNamespace
    class FakeLLM:
        def __init__(self,**kwargs):
            self.n_calls=self.prompt_tokens=self.completion_tokens=0
            self.client=SimpleNamespace(close=lambda:None)
        def generate(self,prompt):
            import re
            self.n_calls+=1
            ids=re.findall(r'- Option: Block ID (\d+) \(stay\)',prompt)
            assert len(ids)==1
            return json.dumps(dict(move_to_block=ids[0],thinking='[POST] Technical fixture.' if '--- Global Message Board' in prompt else 'Technical fixture.'))
    import src.simulation.engine as E
    E.LLM=FakeLLM
sys.argv=[sys.argv[0],*rest]
V.main()
