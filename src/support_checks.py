"""Numerical verification of the support result under its model and violations."""
from pathlib import Path
from itertools import product
from collections import Counter
import numpy as np
import pandas as pd
from choice_support import support,template,gain_counterexample
out=Path(__file__).resolve().parents[1]/'results'/'S294'

def exhaustive():
    rows=[]
    for k in range(2,5):
        for t in range(2,9):
            # One canonical truth per histogram modulo relabeling and
            # trial permutations. Compare against *all* alternative strings.
            arms=np.array(list(product(range(k),repeat=t)))
            v=np.stack([(arms==a).mean(1)for a in range(k)],axis=1)
            q=1-(v*v).sum(1)
            hists=sorted(set(tuple(sorted(x,reverse=True))for x in v))
            checks=[]
            for h in hists:
                p=np.asarray(h)
                y=np.repeat(np.arange(k),np.rint(t*p).astype(int))
                S=support(p);a=(y==arms).mean(1)-v@p
                r=np.divide(np.maximum(-a,0.)**2,q,out=np.zeros_like(q),where=q>1e-10)
                fixed=(S.second+q+2*a).min()
                free=S.second-r.max()
                Z=template(y,k)
                checks.append([abs(fixed-S.fixed_distance2),abs(free-S.free_distance2),
                    abs((Z**3).sum()/t-S.third),abs((Z*Z).sum()/t-S.second)])
            x=np.max(checks,axis=0)
            if max(x)>1.e-11:raise ArithmeticError((k,t,x))
            rows.append(dict(K=k,T=t,histograms=len(hists),alternatives=len(v),tests=len(v)*len(hists),
                    fixed_error=x[0],free_error=x[1],third_error=x[2],second_error=x[3]))
    f=pd.DataFrame(rows);f.to_csv(out/'exhaustive.csv',index=False)
    print('counts',f[['tests','histograms']].sum().to_dict(),'max errors',f.iloc[:,5:].max().to_dict(),flush=True)
def uneven():
    rows=[]
    for t in (6,12,24,48,96,192,384,768,1536,3072,6144):
        for pattern,hist in [('one_dominant',[t-2,1,1]),('two_dominant',[t//2,t//2-1,1]),
                 ('uniform3',[t//3]*3),('uniform6',[t//6]*6),('ambiguous',[t-1,1])]:
            a=support(hist)
            rows.append(dict(T=t,case=pattern,**a.__dict__,distance=np.sqrt(t*a.free_distance2),
                    cubic=t*a.third))
    y=pd.DataFrame(rows)
    y.to_csv(out/'diversity.csv',index=False)
    print(y[y['T']==6144][['case','distance','cubic']].round(7).to_string(index=False))
    n,q=gain_counterexample()
    pd.DataFrame([dict(first=n,second=1,third=1,first_gain=1,second_gain=.01,third_gain=.01,
        cubic=(q**3).sum(),power=(q**2).sum())]).to_csv(out/'counterexample.csv',index=False)
def simulate():
    rng=np.random.default_rng(6294)
    t=24;k=6;r=3
    rows=[]
    for family,h in [('one_dominant',[t-2,1,1]),('two_dominant',[t//2,t//2-1,1]),
                ('uniform3',[t//3]*3),('uniform6',[t//6]*6),('ambiguous',[t-1,1])]:
        key=np.repeat(np.arange(len(h)),h)
        U=np.eye(k)[key]
        expect=support(h)
        group=[]
        for noise in ('gaussian','skew','shared'):
            data=[]
            for _ in range(40):
                n=1000
                shift=4*(rng.normal(size=(n,t,1,r))+rng.normal(size=(n,1,k,r)))
                sh=(n,t,k,r)
                if noise=='gaussian':e=rng.normal(size=sh)
                elif noise=='skew':e=(1-rng.exponential(size=sh))*(1.2-U[...,None]*.6)
                else:e=.4*rng.normal(size=sh)+.7*(1-rng.exponential(size=(n,t,k,1)))
                x=U[...,None]+shift+e
                x-=x.mean(1,keepdims=True)
                x-=x.mean(2,keepdims=True)
                mean=x.mean(-1)
                g=lambda z:z.sum((1,2))/t
                a,b,c=x.transpose(3,0,1,2)
                data.append(np.column_stack([g(mean**2),g(mean**3),g((a*b+a*c+b*c)/3),g(a*b*c)]))
            f=np.vstack(data)
            for j,method in enumerate(('raw2','raw3','cross2','cross3')):
                z=f[:,j]
                se=z.std(ddof=1)/np.sqrt(len(z))
                truth=expect.second if j%2==0 else expect.third
                rows.append(dict(case=family,noise=noise,method=method,N=len(f),target=truth,
                     mean=z.mean(),sd=z.std(ddof=1),se=se,z_error=(z.mean()-truth)/se,positive=(z>0).mean()))
    a=pd.DataFrame(rows)
    a.to_csv(out/'simulation.csv',index=False)
    print('max corrected independent z',a[a.method.str.startswith('cross')&(a.noise!='shared')].z_error.abs().max())
    print(a[(a.noise=='skew')&a.method.str.endswith('3')][['case','method','target','mean','positive']].round(5).to_string(index=False))
if __name__=='__main__':exhaustive();uneven();simulate()
