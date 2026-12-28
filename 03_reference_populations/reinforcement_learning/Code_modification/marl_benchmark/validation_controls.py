"""Private-myopic and uniform joint-policy controls on development cities."""
import numpy as np
import torch
from core import HERE,QNetwork,generate_city,rollout,dump


class Myopic(QNetwork):
    def forward(self,x):
        # Match the report's stay-preferred tie convention.
        return self.features(x)[:,:,13]+x[:,9:18]*1e-7


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    seeds=list(range(100000,100016))
    cities=[generate_city(np.random.default_rng(s))[0] for s in seeds]
    results={}
    for name,mode in [('myopic','greedy'),('random','random')]:
        runs=rollout(Myopic(),cities,seeds,10,mode=mode,stop=False)
        results[name]=dict(n_cities=len(runs),mean_private_reward=float(np.mean([r['mean_private_reward'] for r in runs])),
                           final_poa=float(np.mean([r['final']['poa'] for r in runs])),
                           final_gpop=float(np.mean([r['final']['gpop'] for r in runs])))
    dump(HERE/'validation_controls.json',results)
    print(results)
