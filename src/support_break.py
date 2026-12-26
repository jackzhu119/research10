"""Repeated correspondence and invariance diagnostics for S294c."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from support_fit import *
from support_test import picks,outcome,answers
ROOT=Path(__file__).resolve().parents[1]
def shift(v,rng):
    t,k,r,f=v.X[0].shape
    j=np.arange(r)
    i=(np.arange(t)[:,None]+rng.integers(0,t,size=r))%t
    def change(x):
        return x.transpose(0,2,1,3)[i,j].transpose(0,2,1,3)
    # This is a disruption of time alignment only. Keep the source
    # timestamps as an audit reference, never as a fit feature.
    return Panel(tuple(change(x)for x in v.X),v.rows,v.positions)
def permuted(v,rng):
    t,k,r,f=v.X[0].shape
    i=rng.permutation(t)
    js=[rng.permutation(k)for _ in v.X]
    return Panel(tuple(x[i][:,j]for x,j in zip(v.X,js)),tuple(v.rows[i0]for i0 in i),
          tuple(y[i][:,j]for y,j in zip(v.positions,js))),i,js
def cross(p,k):
    q=[z for s,z in p.items()if s!=k]
    h=learn(q,False)[0]
    return h.get('cross',h['same'])
def validate(p,rng):
    a={s:prepare(x)for s,x in p.items()}
    items={s:permuted(x,rng)for s,x in p.items()}
    b={s:prepare(x[0])for s,x in items.items()}
    ew=[];et=[]
    for s,x in p.items():
        w=cross(a,s);v=cross(b,s)
        d,i,js=items[s]
        ew.append(np.linalg.norm(w-v)/np.linalg.norm(w))
        _,old=picks(x,w);_,new=picks(d,v)
        for f,g,j in zip(old,new,js,strict=True):
            et.append(float(np.max(abs(g-f[i][:,j]))))
    assert max(et)==0
    return dict(max_relative_error=max(ew),max_decision_change=max(et))
def run(base,draws=200):
    rng=np.random.default_rng(261294)
    target=ROOT/'results/S294'
    s=[];records=[]
    truth=pd.read_csv(base/'s294out/summaries.csv.gz')
    for name in GROUPS:
        a=load(base,name)
        y=answers(base,name,a)
        check=validate(a,rng)
        obs=truth[(truth.tag==name)&(truth.model==('same'if name=='char'else 'cross'))].accuracy.mean()
        values=[]
        for j in range(draws):
            q={k:prepare(shift(z,rng))for k,z in a.items()}
            hits=[]
            for k,u in a.items():
                w=cross(q,k)
                f=outcome(*picks(u,w),y[k])[0].mean()
                hits.append(f)
                records.append(dict(tag=name,person=k,iteration=j,accuracy=f))
            values.append(np.mean(hits))
        d=np.array(values)
        s.append(dict(tag=name,**check,observed=obs,mean=d.mean(),sd=d.std(ddof=1),
            lo=np.quantile(d,.025),hi=np.quantile(d,.975),max=d.max(),
            draws=draws,at_least=int(np.sum(d>=obs-1.e-12))))
        print(name,'ok',round(obs,5),round(d.mean(),5),round(d.max(),5),flush=True)
    pd.DataFrame(s).to_csv(target/'disruption.csv',index=False)
    pd.DataFrame(records).to_csv(base/'s294c/shifts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':run(Path(sys.argv[1]))
