"""S168b. Orientation alignment vs past-only centered signed predictions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from stats_common import describe,holm
from paired_feedback_eval import trajectories,generate
from paired_feedback import native
from marginal_reference import Marginal
from native_signal import DEFAULT

def alternatives(x,p,L):
    observer=Marginal(2,L,DEFAULT[:1])
    total=0.
    for i,(a,d) in enumerate(zip(x,p,strict=True)):
        mean=a.mean()
        if i>=2 and i%2==0 and i+1<len(x):
            v=d[np.isfinite(d)]
            assert len(v)>0
            mu,sd=observer.affine()[0]
            yield dict(center=mean-total/i,balanced=(mean-mu)/sd,end=v[-1]-2047.5,raw=mean)
        observer.consume(a[:,None])
        total+=mean

def unit(job):
    root,ds,p=job
    rows=[]
    for idx,(a,x,v,L,s,y) in enumerate(trajectories(root,ds,p)):
        z=list(alternatives(x,v,L))
        d=np.array([q[0] for q in v])
        main=list(generate(x,d,L,s,int(y[0])))
        for w,(j,direct,masks) in zip(z,main,strict=True):
            hard,_,weak=masks['open'][0]
            assert -np.sign(w['raw'])==direct
            votes={k:-np.sign(r) for k,r in w.items()}
            votes.update(hard=hard,weak=weak)
            tr=1-2*y[2*j+1]
            rows.append(dict(axis=a,person=p,run=idx,pair=j+1,prev_mean=w['raw'],
                        **{k:(1+r*tr)*.5 for k,r in votes.items()}))
    return rows

def summarize(t,dest):
    dest.mkdir(exist_ok=True,parents=True)
    q=t.groupby(['axis','person'])[['raw','center','balanced','end','hard','weak']].mean()
    s=q.groupby('axis').mean().join(t.groupby('axis').prev_mean.agg(['min','max','size']))
    ref=pd.read_csv(dest.parent/'S168/main.csv').query('method=="open"').set_index('axis').loc[s.index]
    np.testing.assert_allclose(s[['raw','hard','weak']],ref[['macro_direct','macro_hard','macro_weak']],rtol=0,atol=1e-13)
    s.to_csv(dest/'scores.csv')
    out=[]
    for a,z in q.groupby(level=0):
        for k,h in [('weak','center'),('weak','balanced'),('weak','end'),('hard','end')]:
            out.append(dict(axis=a,predictor=k,reference=h,**describe(z[k]-z[h])))
    e=pd.DataFrame(out)
    e['holm']=holm(e.p);e['sign_holm']=holm(e.sign_p)
    e.to_csv(dest/'effects.csv',index=False)
    print(s.to_string());print(e[['axis','predictor','reference','estimate','lo','hi','positive','holm','sign_holm']].to_string(index=False))

def run(root,log,dest,workers):
    native()
    jobs=[(root,ds,p) for ds,n in [('Stieger',62),('Shin',10)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:t=pd.DataFrame(sum(pool.map(unit,jobs),[]))
    log.mkdir(exist_ok=True,parents=True);t.to_csv(log/'align.csv',index=False)
    summarize(t,dest)

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
