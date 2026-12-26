"""S303b. Matched drift stress tests and finite-sample null comparison."""
from pathlib import Path
from multiprocessing import get_context
import sys
import pandas as pd
import numpy as np
from trial_check import cases,case_draw,NOISE
from gain_orientation import residual,cubic,fifth,polar
from harmonic_check import all_cubic
from harmonic_views import ensemble,moments,compiled
from trial_moment import trial_fifth,trial_cubic
from drift_moment import drift_fifth,mass
out=Path(__file__).resolve().parents[1]/'results/S303'

def trial(job):
    ix,key,noise,panels,b=job
    k=4
    labels,g=cases()[key]
    z=np.asarray(g)[:,None]*np.eye(k)[labels]
    plans={r:compiled(r,5,[moments(r,5)])for r in (3,5)}
    rng=np.random.default_rng([30377,ix])
    data={};rows=[];errors={3:[],5:[]}
    for _ in range(panels//b):
        full=case_draw(rng,b,noise,z,labels)
        for n in [3,5]:
            x=full[:,:n]
            v=residual(x)
            y=v.mean(1)
            a=dict(raw3=cubic(y),cross3=all_cubic(v),raw5=fifth(y),row5=trial_fifth(x),row3=trial_cubic(x),
                   harm5=ensemble(v,fifth,plans[n])[...,0],drift5=drift_fifth(x))
            if n==5:a.update(cross5=polar(v,5))
            # The drift magnitude here is unrelated to natural EEG scales.
            h=drift_fifth(x+30*rng.normal(size=(b,n,1,k)))
            errors[n].append(np.max(np.abs(a['drift5']-h)/(1+abs(a['drift5']))))
            for m,w in a.items():data.setdefault((n,m),[]).append(w)
    vals={k:np.concatenate(v)for k,v in data.items()}
    for (n,m),w in vals.items():
        theta=float((cubic if m.endswith('3')else fifth)(residual(z)))
        if abs(theta)<1.e-12:theta=0.
        se=w.std(ddof=1)/np.sqrt(panels)
        contrast=(w>0).astype(float)-(vals[n,'raw3']>0)
        rows.append(dict(case=key if key!='null'else 'no_signal',noise=noise,n=n,method=m,panels=panels,target=theta,
            mean=w.mean(),sd=w.std(ddof=1),se=se,z_error=(w.mean()-theta)/se,positive=(w>0).mean(),
            vs_raw3=contrast.mean(),diff_se=contrast.std(ddof=1)/np.sqrt(panels),
            relative=w.var()/vals[n,'cross5'].var()if n==5 and m.endswith('5')else np.nan,
            shift_error=max(errors[n])if m=='drift5'else np.nan))
    return rows

def null(job):
    ix,t,name,n,b=job
    rng=np.random.default_rng([3030808,ix])
    a=[];k=4
    for j in range(n//b):
        e=rng.normal(size=(b,5,t,k))
        if name=='skew':e=.5*e+.65*(1-rng.exponential(size=(b,5,t,1)))*np.array([1,2,-1,-.5])
        if name=='circular':
            angle=rng.uniform(size=(b,5,t,1))*2*np.pi
            e=np.cos(np.arange(k)*.9+angle)
        a.append(np.stack([drift_fifth(e),polar(residual(e),5)],axis=1))
    a=np.vstack(a)
    v=mass(t,5);target=v[0]/v.sum()
    s=a*a
    ratio=s[:,0].mean()/s[:,1].mean()
    se=(s[:,0]-ratio*s[:,1]).std(ddof=1)/np.sqrt(len(a))/s[:,1].mean()
    return dict(T=t,noise=name,draws=n,theory=target,ratio=ratio,se=se,z_error=(ratio-target)/se,
          squared_corr=np.corrcoef(a.T)[0,1]**2,mean=a[:,0].mean(),sd=a[:,0].std(ddof=1))

def run(panels=5000,b=100):
    items=[(i,x,y,panels,b)for i,(x,y)in enumerate((x,y)for x in cases()for y in NOISE)]
    jobs=[(i,t,k,20000,b)for i,(t,k)in enumerate((t,k)for t in [3,4,9,20]for k in ['normal','skew','circular'])]
    out.mkdir(exist_ok=True)
    with get_context('spawn').Pool(2)as pool:
        r=pd.DataFrame([v for z in pool.imap(trial,items)for v in z])
        r.to_csv(out/'drift.csv',index=False)
        print('shift',r.shift_error.max(),flush=True)
        print(r[(r.n==3)&(r['case']=='three_varying')].pivot(index='noise',columns='method',values='positive').round(4).to_string(),flush=True)
        print(r[r.method=='drift5'].pivot_table(index='noise',columns='n',values='z_error',aggfunc=lambda z:max(abs(z))).round(2).to_string(),flush=True)
        q=pd.DataFrame(pool.imap(null,jobs))
        q.to_csv(out/'null.csv',index=False)
        print(q.round(5).to_string(index=False))
if __name__=='__main__':run()
