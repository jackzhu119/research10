"""S302. Same panels, different independence structures, two/three/five views."""
from pathlib import Path
import numpy as np
import pandas as pd
from multiprocessing import get_context
from trial_moment import trial_fifth,trial_cubic
from gain_checks import cases
from gain_orientation import residual,fifth,cubic,polar
from harmonic_views import ensemble,moments,compiled
from harmonic_check import all_cubic,noise_gen
from sparse_sign import margin
out=Path(__file__).resolve().parents[1]/'results/S302'
NOISE=('gaussian_unit','skew','row_skew','cycle_shift','cross_trial','cell_shared')
def case_draw(rng,b,noise,signals,labels):
    t,k=signals.shape
    # Fixed offsets are arbitrary but identical in every repeat.
    fixed=2*np.cos(np.arange(k)[None,:])+1.5*np.sin(np.arange(t)[:,None])
    shift=2*rng.normal(size=(b,5,t,1)) # arbitrary row offsets
    if noise in ['gaussian_unit','skew','cell_shared']:
        e=noise_gen(rng,noise,b,k,labels)
    else:
        a=np.sin(np.arange(k))
        e=.45*rng.normal(size=(b,5,t,k))
        if noise=='row_skew':
            e+=(1-rng.exponential(size=(b,5,t,1)))*a
        elif noise=='cycle_shift':
            e+=1-rng.exponential(size=(b,5,1,k))
        elif noise=='cross_trial':
            e+=(1-rng.exponential(size=(b,5,1,k)))*(.4+signals)
        else:raise ValueError(noise)
    return fixed+signals+shift+e
def batch(args):
    j,key,noise,panels,b=args
    k=4
    labels,g=cases()[key]
    z=np.asarray(g)[:,None]*np.eye(k)[labels]
    truth=float(fifth(residual(z)))
    if abs(truth)<1.e-12:truth=0.
    plans={n:compiled(n,5,[moments(n,5)])for n in (3,5)}
    rng=np.random.default_rng([299302,j])
    d={};ans=[]
    for _ in range(panels//b):
        full=case_draw(rng,b,noise,z,labels)
        for n in (2,3,5):
            x=full[:,:n]
            v=residual(x)
            z0=v.mean(1)
            a={'raw3':cubic(z0),'raw5':fifth(z0)}
            if n==2:
                a.update(pair5=trial_fifth(x,'pair'),pair3=trial_cubic(x,'pair'))
            else:
                a.update(harm5=ensemble(v,fifth,plans[n])[...,0],cross3=all_cubic(v),
                         row3=trial_cubic(x),row5=trial_fifth(x),row_harm5=trial_fifth(x,'harmonic'))
                if n==5:a.update(cross5=polar(v,5))
            for m,s in a.items():d.setdefault((n,m),[]).append(s)
    d={k0:np.concatenate(u)for k0,u in d.items()}
    for (n,m),x in d.items():
        assert np.isfinite(x).all()and len(x)==panels
        target=float(cubic(residual(z)))if m.endswith('3')else truth
        if abs(target)<1.e-12:target=0.
        se=x.std(ddof=1)/np.sqrt(len(x))
        ref=d.get((n,'cross'+m[-1]),None)
        diff=(x>0).astype(float)-(d[n,'raw3']>0)
        ans.append(dict(case=key if key!='null'else 'no_signal',alias=bool(margin(z)==0),noise=noise,n=n,
                        draws=panels,method=m,target=target,mean=x.mean(),sd=x.std(ddof=1),se=se,z_error=(x.mean()-target)/se,
                        rmse=np.sqrt(np.mean((x-target)**2)),positive=(x>0).mean(),vs_raw3=diff.mean(),
                        diff_se=diff.std(ddof=1)/np.sqrt(len(x)),ratio=x.var()/ref.var()if ref is not None else np.nan))
    return ans
def run(n=20000,b=400):
    out.mkdir(exist_ok=True)
    jobs=[(i,x,y,n,b)for i,(x,y)in enumerate((x,y) for x in cases()for y in NOISE)]
    with get_context('spawn').Pool(2)as pool:t=pd.DataFrame([v for z in pool.imap(batch,jobs)for v in z])
    t.to_csv(out/'repeat.csv',index=False)
    q=t[t.method.isin(['cross5','row5','row3','harm5','pair5','row_harm5'])]
    a=q.pivot_table(index='noise',columns=['n','method'],values='z_error',aggfunc=lambda r:max(abs(r)))
    print(a.round(3).to_string())
    a.to_csv(out/'max_standardized_bias.csv')
    print(t[(t.n==3)&(t['case']=='three_varying')].pivot(index='noise',columns='method',values='positive').round(4).to_string())
    print(t[(t.n==5)&(t.method=='row5')].pivot(index='noise',columns='case',values='ratio').round(4).to_string())
if __name__=='__main__':run()
