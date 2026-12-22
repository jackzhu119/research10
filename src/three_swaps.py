"""S213. Exact three-letter tables for a bounded number of random transpositions.

Relabel classes so initial word, sub, mi is 0,1,2. With m copies of each
original row, the state is the 3 by 3 table of current class by original
position type. Every string with the same table has the same mass by
symmetry under permutations within each initial row. An ordered pair of
positions from distinct rows and distinct columns changes two assignments
and has multiplicity count_ij * count_kl. Swaps within a row or same-letter
swaps, including choosing the same position twice, are self transitions.
Use integer path counts out of (3m)^(2s). The maximum-entropy comparison
has uniform balanced-string base measure tilted by exp(t*trace(table)),
with t fixed by the theoretical mean under the half-length hypothesis.
No observed match counts are used to determine this tilt.
"""
from collections import defaultdict
from math import factorial,prod
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import softmax
from proteus_source import counts,describe,holm

def tables(m):
    a=[(i,j,m-i-j) for i in range(m+1) for j in range(m-i+1)]
    for x in a:
        for y in a:
            z=tuple(m-i-j for i,j in zip(x,y))
            if min(z)>=0:yield x+y+z

def moves(t,m):
    s=(3*m)**2
    for i in range(9):
        if not t[i]:continue
        for j in range((i//3+1)*3,9):
            if i%3==j%3 or not t[j]:continue
            g=list(t);g[i]-=1;g[j]-=1;g[(i//3)*3+j%3]+=1;g[(j//3)*3+i%3]+=1
            w=t[i]*t[j]*2
            s-=w
            yield tuple(g),w
    assert s>=0
    yield t,s

def chain(m,stages):
    start=tuple(m if i%4==0 else 0 for i in range(9))
    state={start:1};cache={};out={0:state}
    for step in range(1,max(stages)+1):
        other=defaultdict(int)
        for t,c in state.items():
            if t not in cache:cache[t]=list(moves(t,m))
            for q,w in cache[t]:other[q]+=c*w
        state=dict(other)
        assert sum(state.values())==(3*m)**(2*step)
        if step in stages:out[step]=state
    return out

def law(m):
    N=3*m
    if N%2:raise ValueError
    a=list(tables(m));z=np.array(a,int)
    cnt=[factorial(m)**3//prod(factorial(i) for i in r) for r in a]
    assert sum(cnt)==factorial(N)//factorial(m)**3
    total=sum(cnt)
    d=pd.DataFrame(dict(key=['.'.join(map(str,r)) for r in a],match=z[:,::4].sum(1),
                     cycle=abs(z[:,1]-z[:,3]),strings=cnt,uniform=[q/total for q in cnt]))
    assert (abs(z[:,1]-z[:,3])==abs(z[:,2]-z[:,6])).all()
    paths=chain(m,[m,N//2])
    for model,steps in [('per_class',m),('half',N//2)]:
        p=np.array([paths[steps].get(r,0)/N**(2*steps) for r in a])
        d[model]=p
        exact=(1+2*(1-2/N)**steps)/3
        np.testing.assert_allclose([p.sum(),p@d.match/N],[1,exact],rtol=1.e-13)
    logu=np.log(d.uniform.to_numpy());hits=d.match.to_numpy()
    mu=d.half@hits
    theta=brentq(lambda s:softmax(logu+hits*s)@hits-mu,0,10)
    d['tilt']=softmax(logu+theta*hits)
    np.testing.assert_allclose(d.tilt@hits,mu,rtol=1.e-12)
    return d.set_index('key')

MODELS=['uniform','per_class','half','tilt']

def profile(d,m):
    rows=[]
    for h in MODELS:
        p=d[h]
        mean=p@d.match
        ix=p>0
        rows.append(dict(n=3*m,law=h,tables=len(p),supported=ix.sum(),expected=mean/(3*m),
              variance=p@((d.match-mean)**2),cycle=p@d.cycle,perfect=p[d.match==3*m].sum(),
              tv_half=.5*abs(d.half-p).sum(),
              kl_to_half=(p[ix]@np.log(p[ix]/d.half[ix])) if (d.half[ix]>0).all() else np.inf))
    return rows

def compare(x,ref):
    c=counts(2-x.y.to_numpy())
    assert (c.sum(0)==len(x)//3).all()
    r=ref.loc['.'.join(map(str,c.ravel()))]
    out=dict(hit=int(r.match),cycle=int(r.cycle),n=len(x))
    for name in MODELS:
        p=ref[name];mu=p@ref.match
        var=p@((ref.match-mu)**2)
        out[name+'_support']=int(r[name]>0)
        out[name+'_log_vs_uniform']=np.log(r[name]/r.uniform) if r[name] else -np.inf
        out[name+'_tail']=p[p<=r[name]].sum()
        out[name+'_z2']=(r.match-mu)**2/var
    return out

def run(prev,log,dest):
    for p in [log,dest]:p.mkdir(exist_ok=True,parents=True)
    obs=pd.read_csv(prev/'trials.csv')
    runs=pd.read_csv(prev/'orders.csv')
    refs={m:law(m) for m in [10,12]}
    for m,t in refs.items():t.to_csv(log/f'law_{m}.csv')
    spec=pd.DataFrame([v for m,t in refs.items() for v in profile(t,m)])
    spec.to_csv(dest/'laws.csv',index=False)
    out=[]
    for r in runs.itertuples():
        k=obs[obs.file==r.file];assert len(k)==r.n
        out.append(dict(file=r.file,person=r.person,interface=r.interface,phase=r.phase,
                   **compare(k,refs[r.n//3])))
    a=pd.DataFrame(out)
    a.to_csv(log/'runs.csv',index=False)
    groups=['interface','phase']
    summary=[];tests=[]
    for (arm,phase),v in a.groupby(groups):
        for name in MODELS:
            support=v[name+'_support'].astype(bool);z=v[name+'_log_vs_uniform']
            summary.append(dict(interface=arm,phase=phase,study_model=name,runs=len(v),
                people=v.person.nunique(),supported=support.sum(),unconditional_mean=z.mean(),
                supported_log_mean=z[support].mean(),rare_tables=(v[name+'_tail']<.05).sum(),
                standardized_second=v[name+'_z2'].mean(),cycle=v.cycle.mean()))
        for h in ['uniform','tilt']:
            u=v.half_log_vs_uniform-v[h+'_log_vs_uniform']
            if not np.isfinite(u).all() or v.person.nunique()<2:continue
            q=u.groupby(v.person).mean()
            tests.append(dict(interface=arm,phase=phase,ref=h,**describe(q)))
    b=pd.DataFrame(summary);b.to_csv(dest/'comparisons.csv',index=False)
    t=pd.DataFrame(tests)
    for k in ['p','sign_p']:t['holm_'+k]=holm(t[k])
    t.to_csv(dest/'effects.csv',index=False)
    print(spec.round(5).to_string(index=False))
    print(b[b.interface=='Graz'].round(5).to_string(index=False))
    print(t[['interface','phase','ref','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
