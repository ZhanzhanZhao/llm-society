# Core maximum-likelihood estimator used for the reported results.
# The three fitted parameters are alpha, beta, and the stay intercept gamma.
# Each observed decision contributes one categorical likelihood term.
# Candidate actions are not treated as independent observations.

"""Fit immediate social-preference alpha from full candidate sets, including Stay.

P(a) proportional to exp(beta*(delta_self+alpha*delta_others)+gamma*is_stay).
Profile ranges are descriptive likelihood-support ranges, NOT independent-run CIs.
"""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

def read_events(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]

# Build padded candidate features: own utility change, others utility change, and stay indicator.
def design(events):
    n, k = len(events), max(len(e['candidates']) for e in events)
    x = np.zeros((n,k,3)); valid=np.zeros((n,k), dtype=bool); y=np.zeros(n,dtype=int)
    for t,e in enumerate(events):
        found=[]
        for j,c in enumerate(e['candidates']):
            d=float(c['delta_self']); b=float(c['delta_system'])-d
            x[t,j]=[d,b,int(c['target']==e['from_block'])]; valid[t,j]=True
            if c['target']==e['to_block']: found.append(j)
        if len(found)!=1: raise ValueError('Chosen target must occur once among candidates')
        y[t]=found[0]
        if x[t,:len(e['candidates']),2].sum()!=1: raise ValueError('Stay missing/duplicated')
    if not np.isfinite(x).all(): raise ValueError('Nonfinite utility')
    return x,valid,y

# Jointly fit all three parameters; alpha is bounded by the caller-specified upper limit.
def fit(events, upper=1.0, profile=True):
    x,valid,y=design(events); n=len(events); ix=np.arange(n)
    # Return the negative log likelihood and its analytic gradient.
    def obj(q):
        alpha,beta,gamma=q
        v=x[:,:,0]+alpha*x[:,:,1]
        z=np.where(valid,beta*v+gamma*x[:,:,2],-np.inf)
        # Use log-sum-exp for numerical stability; invalid padded candidates have zero probability.
        norm=logsumexp(z,axis=1); p=np.exp(z-norm[:,None])
        # Subtract the observed one-hot choice from the predicted probability vector.
        resid=p.copy();resid[ix,y]-=1
        loss=np.sum(norm-z[ix,y])
        grad=np.array([np.sum(resid*beta*x[:,:,1]), np.sum(resid*v),np.sum(resid*x[:,:,2])])
        return loss,grad
    # Use the same parameter bounds as in the reported analysis.
    bounds=[(0,upper),(0,10000),(-30,30)]
    # Try three alpha starting points and retain the solution with the smallest objective.
    fits=[minimize(obj,[a,10,0],jac=True,bounds=bounds,method='L-BFGS-B',
                   options={'maxiter':2000,'ftol':1e-12,'gtol':1e-7}) for a in (0,upper/2,upper)]
    best=min(fits,key=lambda r:r.fun); alpha,beta,gamma=best.x
    z=np.where(valid,beta*(x[:,:,0]+alpha*x[:,:,1])+gamma*x[:,:,2],-np.inf)
    accuracy=float(np.mean(np.argmax(z,axis=1)==y))
    result={'n_decisions':n,'n_stays':int(sum(e['from_block']==e['to_block'] for e in events)),
            'alpha':float(alpha),'beta':float(beta),'gamma_stay':float(gamma),
            'negative_log_likelihood':float(best.fun),'mean_log_loss':float(best.fun/n),
            'in_sample_top1_accuracy':accuracy,'optimizer_success':bool(best.success),
            'alpha_allowed_range':[0,upper],'alpha_on_boundary':bool(alpha<1e-5 or alpha>upper-1e-5),
            'nuisance_on_boundary':bool(beta>9999 or abs(gamma)>29.99),
            'all_candidates_and_stays_included':True}
    # Optional profile support is descriptive and is not a calibrated confidence interval.
    if profile:
        rows=[]
        for a in np.linspace(0,upper,101):
            def fixed(q):
                loss,g=obj([a,*q]);return loss,g[1:]
            fits2=[minimize(fixed,start,jac=True,bounds=bounds[1:],method='L-BFGS-B',
                            options={'maxiter':1000,'ftol':1e-11}) for start in ([beta,gamma],[1,0])]
            opt=min(fits2,key=lambda r:r.fun)
            rows.append({'alpha':float(a),'nll':float(opt.fun),'beta':float(opt.x[0]),'gamma':float(opt.x[1])})
        result['profile']=rows
        support=[r['alpha'] for r in rows if 2*(r['nll']-best.fun)<=3.841459]
        result['profile_support_lr3_84_grid']=[min(support),max(support)] if support else None
        result['profile_note']='Descriptive likelihood support only; serially dependent decisions, not a population confidence interval.'
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('events');p.add_argument('--out',required=True)
    args=p.parse_args();events=read_events(args.events)
    results={'source':str(Path(args.events).resolve()),'all_rounds':fit(events),
             'first_round':fit([e for e in events if e['round']==0]),
             'expanded_alpha_0_to_3':fit(events,upper=3,profile=False)}
    Path(args.out).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='profile'} for k,v in results.items() if isinstance(v,dict)},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
