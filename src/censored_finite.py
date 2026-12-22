"""S206. Exact run-profile audits and optional evidence under coarsening."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from math import comb,prod
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from design_finite import paths
from censored_design import profile,profile_size,profile_law,paired_law,affine,evidence
from design_evidence import local
from rank_finite import poly

def trial(y,law,case):
    wealth=peak=F(1);naive=F(1);c=[]
    for i,(label,p) in enumerate(zip(y,law)):
        # Two finite times differ by 1. Either the early detector is + or
        # it is -. Both completions are observed as successes. Some nulls
        # also include a pair of timeouts. The illegal case treats two
        # early outputs as impossible when in fact both can be early.
        high=F(3,4) if sum(y[:i])%2==0 else F(4,5)
        early=1-y[i-1] if i else 1
        r=high if early else 1-high
        if case=='timeout' and i%3==1:r=1-high if label else high
        if case=='false_spacing':r=high if label else 1-high
        if case=='current':r=high if label else 1-high
        gain=r if label else 1-r
        wealth*=gain/(p*r+(1-p)*(1-r))
        naive*=2*gain;peak=max(peak,wealth);c.append(float(r))
    z=evidence(y,list(map(float,law)),c)
    np.testing.assert_allclose(np.exp(z.sum()),float(wealth),rtol=1.e-12)
    return wealth,peak,naive

def group(bank,key,case):
    w=peak=bad=F(0);dist=defaultdict(F);n=len(bank)
    for y in bank:
        p=profile_law(y,key,True) if key else list(map(F,paired_law(y)))
        mass=prod(q if t else 1-q for q,t in zip(p,y))
        assert mass==F(1,n)
        a,b,c=trial(y,p,case)
        w+=a*mass;bad+=c*mass;dist[b]+=mass
    mass=F(0)
    for v in sorted(dist,reverse=True):
        mass+=dist[v];peak=max(peak,mass*v)
    if case in ('carry','timeout'):
        assert w<=1 and peak<=1
        if case=='carry':assert w==1
    return w,bad,peak

def finite(m):
    bank=[tuple(map(int,y)) for y in paths(m)]
    profiles=defaultdict(list)
    for y in bank:profiles[profile(y)].append(y)
    for k,v in profiles.items():
        assert len(v)==profile_size(k)
        for y in v:
            p=profile_law(y,k,True)
            for t in range(len(y)):
                assert profile_law(y[:t+1],k,True)==p[:t+1]
    pairs=[tuple(j for v in a for j in (v,1-v)) for a in product([0,1],repeat=m)]
    out=[]
    for name,cohorts in [('profiles',profiles),('paired',{None:pairs})]:
        n=sum(map(len,cohorts.values()))
        for case in ['carry','timeout','false_spacing','current']:
            u=v=F(0);peak=0
            for key,seq in cohorts.items():
                a,b,c=group(seq,key,case)
                w=F(len(seq),n);u+=w*a;v+=w*b;peak=max(peak,c)
            out.append(dict(m=m,model=name,case=case,paths=n,profiles=len(cohorts),endpoint=float(u),
                 wrong_fair=float(v),crossing=float(peak),exact=str(u)))
    return out

def integrated(m):
    rows=[]
    for case in ['carry','timeout']:
        peaks=defaultdict(list)
        for y in paths(m):
            f=np.where(np.r_[1,1-y[:-1]],.75,.25)
            if case=='timeout':
                f[1::3]=np.where(y[1::3],.25,.75)
            h,d,a,n,l,u=local(y,2*f-1,m)
            z=affine(y,f,m)
            seq=[]
            for i in range(len(y)):
                q=[poly([F(float(d[j]))*(int(h[j])-F(k-int(a[j]),int(n[j]))) for j in range(i+1)])
                   for k in range(l[i],u[i]+1)]
                seq.append(min(q))
            np.testing.assert_allclose(np.exp(z),list(map(float,seq)),rtol=1.e-12)
            peaks[l[-1]].append((seq[-1],max([F(1)]+seq)))
        for k,vals in peaks.items():
            assert len(vals)==comb(m,int(k))**2
            mean=sum(a for a,b in vals)/len(vals)
            peak=max(b*(i+1)/len(vals) for i,b in enumerate(sorted((b for a,b in vals),reverse=True)))
            assert mean<=1 and peak<=1
            rows.append(dict(m=m,case=case,k=k,n=len(vals),mean=float(mean),crossing=float(peak)))
    return rows

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    cases=pd.DataFrame([r for m in range(1,7) for r in finite(m)])
    tests=pd.DataFrame([r for m in range(1,6) for r in integrated(m)])
    cases.to_csv(dest/'profiles.csv',index=False);tests.to_csv(dest/'affine.csv',index=False)
    print(cases[cases.m==6].drop(columns='exact').round(4).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
