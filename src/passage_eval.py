"""S86. Scale-free first-passage incompatibilities on early trials."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from repr_blocks import READERS,jobs,REPS
from memory_boundary import law
from startup_moments import location_scale
from occupancy import rolling
from passage_interval import bounds,intersection
from stats_common import describe,holm
KEY=['dataset','axis','task','representation','transform','canonical']

def evaluate(b,rep):
    default,rule=law(b);a=b.project(rep)
    mom,count=rolling(a,rule)
    mu,sd=location_scale(mom[:,0,1])
    ix=np.flatnonzero((a.run>1)&(a.n<a.cap))
    if not len(ix):return
    assert np.isfinite(sd[ix]).all() and count[ix].min()>0
    active=[(a.x[i][:,0]-mu[i])/sd[i] for i in ix]
    modes={'pending':active}
    if rep==default:
        warm=np.concatenate([x for x,r in zip(a.x,a.run,strict=True) if r==1])
        modes['fixed']=[(a.x[i][:,0]-warm.mean())/warm.std() for i in ix]
        modes['reversed']=[x[::-1] for x in active]
    for method,pack in modes.items():
        z=np.array([bounds(v) for v in pack])
        a1,a2,a3,a4=intersection(z[:,:2],a.run[ix])
        lo,hi,side=z.T
        yield dict(dataset=b.dataset,person=b.person,axis=b.axis,task=b.task,representation=rep,
                   transform=method,canonical=rep==default,n=len(ix),possible=(lo<hi).sum(),
                   sign=(side==b.actual[ix]).sum(),feasible_same=a1,pairs_same=a2,feasible_cross=a3,pairs_cross=a4,
                   lower=lo,upper=hi)
def worker(job):
    base,ds,p=job
    rows=[r for b in READERS[ds](base,p) if b.dim==1 for rep in (REPS if ds=='Forenzo' else [law(b)[0]])
          for r in evaluate(b,rep)]
    out=[]
    for k,q in pd.DataFrame(rows).groupby(KEY):
        sm=q.drop(columns=KEY+['person','lower','upper']).sum()
        out.append(dict(zip(KEY,k),person=p,**sm.to_dict(),median_lower=np.median(np.concatenate(q.lower.tolist())),
                        median_upper=np.median(np.concatenate(q.upper.tolist()))))
    return pd.DataFrame(out)
def run(base,dest,threads):
    with ProcessPoolExecutor(max_workers=threads) as pool:
        t=pd.concat(pool.map(worker,[j for j in jobs(base) if j[1]!='Wang']),ignore_index=True)
    assert (t.n>0).all() and (t.pairs_cross>0).all() and (t.pairs_same>0).all()
    t=t.assign(possible_pct=100*t.possible/t.n,sign_pct=100*t.sign/t.n,
               within_pct=100*t.feasible_same/t.pairs_same,cross_pct=100*t.feasible_cross/t.pairs_cross)
    summary=[]
    for k,q in t.groupby(KEY):
        m=q[['possible_pct','sign_pct','within_pct','cross_pct']].mean()
        summary.append(dict(zip(KEY,k),people=len(q),attempts=q.n.sum(),valid=q.possible.sum(),**m.to_dict(),
               typical_lower=q.median_lower.median(),typical_upper=q.median_upper.median(),
               pairs_same=q.pairs_same.sum(),pairs_cross=q.pairs_cross.sum()))
    s=pd.DataFrame(summary)
    effects=[]
    for axis,q in t.query("dataset=='Forenzo' and canonical and transform=='pending'").groupby('axis'):
        z=q.pivot(index='person',columns='task',values='cross_pct')
        for task in ('OSA','MIOSA'):effects.append(dict(axis=axis,control=task,**describe(z.MI-z[task])))
    e=pd.DataFrame(effects)
    assert len(e)==4
    e['holm']=holm(e.p)
    dest.mkdir(exist_ok=True,parents=True)
    s.to_csv(dest/'compatibility.csv',index=False)
    e.to_csv(dest/'changes.csv',index=False)
    print(s.query("canonical and transform=='pending'").iloc[:,[0,1,2,6,7,9,10,11,12,13,14]].round(3).to_string(index=False))
    print(e.round(4).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
