"""Evaluate boundary state hypotheses on the remainder, without changing release clocks."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from repr_blocks import READERS,jobs
from memory_boundary import law
from contact_fast import native
from cursor import binding,render
from exit_balance import paths
from reset_path import infer

STATS=['blocks','held','C','P','Z','inferred','fixes','losses','ticks','match_C','match_inferred','singular_candidates']
def check_position(n,xy,z):
    total=0
    for j in range(z.shape[1]):
        _,view,_=render(54.6*z[:,j],n)
        total+=np.sum((abs(xy[:,j]-view)<=1e-6)|(~np.isfinite(xy[:,j])&~np.isfinite(view)))
    return total

def score(base,b):
    rep,rule=law(b)
    a=b.project(rep)
    out=[]
    for label,models,ix in infer(a,rule):
        preds={k:v.predict(ix) for k,v in models.items()}
        actual=np.column_stack([b.actual[ix],b.n[ix]])
        exact={k:(u==actual).all(axis=1) for k,u in preds.items()}
        ref=exact['C'];fit=exact['inferred']
        record=dict(**b.meta(),**label,singular_candidates=int((~np.isfinite(models["Z"].sd[b.run==label["run"]])).any()),blocks=1,held=len(ix),**{k:v.sum() for k,v in exact.items()},
                    fixes=(~ref&fit).sum(),losses=(ref&~fit).sum(),ticks=0,match_C=0,match_inferred=0)
        if b.dataset=='Stieger' and models['inferred'] is not models['C']:
            data=paths(base,b,True)
            obs=2047.5+np.concatenate([data[i][1:] for i in ix])
            record.update(ticks=obs.size,**{'match_'+k:check_position(b.n[ix],obs,models[k].normalized(ix))
                        for k in ('C','inferred')})
        out.append(record)
    return out
def unit(job):
    base,ds,p,*corr=job
    return [x for b in READERS[ds](base,p,*corr) if b.cap==151 for x in score(base,b)]

def run(base,overlay,tmp,dest,nworkers):
    native();binding()
    task=[(*j,overlay) if j[1]=='Stieger' else j for j in jobs(base) if j[1]!='Wang']
    with ProcessPoolExecutor(nworkers) as pool:t=pd.DataFrame([r for part in pool.map(unit,task) for r in part])
    assert (t.inferred==t.C+t.fixes-t.losses).all()
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    t.to_csv(tmp/'boundaries.csv.gz',index=False)
    for key,cols in [('total',['dataset']),('by_run',['dataset','axis','task','run']),
                     ('states',['dataset','feasible','chosen','prior_start','run'])]:
        s=t.groupby(cols)
        s[STATS].sum().join(s.person.nunique().rename('people')).reset_index().to_csv(dest/(key+'.csv'),index=False)
    print(t.groupby(['dataset','feasible'])[STATS].sum().to_string())
    print(t.groupby('dataset')[STATS].sum().to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
