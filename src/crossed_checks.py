"""S317. Integer operator checks and fixed-panel stress tests."""
from pathlib import Path
from itertools import combinations,product
from collections import Counter
import numpy as np
import pandas as pd
from crossed_simplex import route,plan,run_plan
from crossed_balance import balanced,balanced_estimate
from population_spectrum import elementary
from context_estimator import grid
from design_area import contexts,prepare,evaluate
from spectral_bridge import center
ROOT=Path(__file__).resolve().parents[1]

def design(s,t):
    A,C=contexts(*grid(s,t))
    return A.astype(int)
def check_route(s,t,ix):
    a,b,mode=route(s,t,ix)
    n=s*t
    R=np.eye(n,s*t+s+t,dtype=int)[list(ix)]
    V=R[1:]-R[:1]
    M=design(s,t)
    assert np.array_equal(a@M,V)and np.array_equal(b@M,V)
    return mode
def survey():
    for s,t in product(range(2,6),repeat=2):
        M=design(s,t);n=s*t
        I=np.eye(n,s*t+s+t,dtype=int)
        for q in range(2,min(s,t)+1):
            branch=Counter()
            for ix in combinations(range(n),q):
                a,b,mode=route(s,t,ix)
                V=I[list(ix[1:])]-I[ix[0]]
                assert np.array_equal(a@M,V)and np.array_equal(b@M,V)
                assert not np.any(a.any(0)&b.any(0))
                branch[mode]+=1
            yield dict(s=s,t=t,k=q-1,total=sum(branch.values()),**{k:branch[k]for k in ['rows','columns','matching','spare']})
def samples():
    rng=np.random.default_rng(31793)
    for s,t,k in [(3,3,1),(3,3,2),(3,4,2),(4,3,2),(4,4,3)]:
        n=s*t;M=design(s,t)
        h=plan(s,t,k);g=balanced(s,t,k)
        assert not np.any(g[0].any(1)&g[1].any(1))
        err=[];raw=[];sensitivity=[];truth=[];inv=[]
        for p in (5,2*n+1):
            T=rng.normal(size=(M.shape[1],p));Y=M@T
            U=center(T[:n]);ref=elementary(U.T@U/n,k)
            a=run_plan(Y,h);b=balanced_estimate(Y,g)
            np.testing.assert_allclose([a,b],ref,rtol=1e-10,atol=1e-9)
            truth.extend([abs(a-ref),abs(b-ref)])
            Z=Y+rng.normal(size=Y.shape)
            Z1=Z+M[:,n:]@rng.normal(size=(s+t,p))*20
            u=balanced_estimate(Z,g);v=balanced_estimate(Z1,g)
            sensitivity.append(abs(u-v))
            np.testing.assert_allclose(u,v,rtol=1e-9,atol=1e-8)
            r0=run_plan(Z,h)
            for j in range(5):
                idx=np.arange(n).reshape(s,t)[np.ix_(rng.permutation(s),rng.permutation(t))].ravel()
                W=Z[np.r_[idx,idx+n]]
                swap=np.arange(n).reshape(s,t).T.ravel()
                W2=W[np.r_[swap+n,swap]]
                inv.append(abs(u-balanced_estimate(W,g)))
                inv.append(abs(u-balanced_estimate(W2,balanced(t,s,k))))
                raw.append(abs(r0-run_plan(W,h)))
        if max(inv)>1e-8:raise ArithmeticError((s,t,k,inv))
        yield dict(s=s,t=t,k=k,subsets=len(h[0]),alternatives=len(g[0]),
            truth_err=max(truth),shift=max(sensitivity),raw_label=max(raw),balanced_label=max(inv))
def atoms():
    r=np.random.default_rng(31745)
    for s,t,k in [(2,2,1),(3,3,2),(3,4,2),(4,4,3)]:
        n=s*t;A=design(s,t)
        M=r.normal(size=(A.shape[1],4))
        f=A@M
        ix=np.unique(np.r_[np.arange(min(n,4)),n+np.arange(min(n,4))])
        p=np.linspace(.1,.78,len(ix));v=np.array(list(product([0,1],repeat=len(p))))
        w=np.prod(np.where(v,p,1-p),axis=1)
        Y=np.broadcast_to(f,(len(v),)+f.shape).copy()
        Y[:,ix]+=(v-p)[:,:,None]*r.normal(size=(len(p),4))*2
        u=center(M[:n])
        expected=elementary(u.T@u/n,k)
        estimate=[];g=balanced(s,t,k)
        for chunk in np.array_split(Y,16):
            estimate.extend(balanced_estimate(chunk,g))
        est=w@estimate
        assert np.isclose(expected,est,atol=1e-10)
        yield dict(s=s,t=t,k=k,atoms=len(w),random_cells=len(p),truth=expected,estimate=est,
               variance=w@((np.asarray(estimate)-est)**2),error=abs(est-expected))
def efficiency():
    r=np.random.default_rng(78067)
    for s,t,k in [(3,3,2),(3,4,2),(4,4,3)]:
        n=s*t;A,C=contexts(*grid(s,t));g=balanced(s,t,k);h=plan(s,t,k)
        p=4;theta=r.normal(size=(A.shape[1],p))
        z=theta[:n].copy();off=theta[n:].copy();theta[n:]=0
        if k==2:l=prepare(A,C/np.sqrt(n))
        truth=elementary(center(z).T@center(z)/n,k)
        for hetero in (False,True):
            scale=np.linspace(.15,.9,len(A))[:,None]if hetero else .6
            m=3200 if k==2 else 640
            noise=(r.exponential(size=(m,len(A),p))-1)*scale
            W=A@theta+noise
            original=dict(known=elementary(center(W[:,:n]).swapaxes(1,2)@center(W[:,n:])/n,k))
            for a in [0,10]:
                Y=W+a*(A[:,n:]@off)
                if not a:
                    parts=np.array_split(Y,m//32)
                    original['raw']=np.concatenate([run_plan(y,h)for y in parts])
                    original['balanced']=np.concatenate([balanced_estimate(y,g)for y in parts])
                else:
                    np.testing.assert_allclose(balanced_estimate(Y[:16],g),original['balanced'][:16],atol=1e-9)
                if k==2:original['joint']=evaluate(l,Y)
                for method,v in original.items():
                    se=v.std(ddof=1)/np.sqrt(len(v))
                    yield dict(s=s,t=t,k=k,unequal=hetero,amplitude=a,draws=m,method=method,
                      expectation=truth,mean=v.mean(),sd=v.std(ddof=1),se=se,
                      error_se=(v.mean()-truth)/se,mse=np.mean((v-truth)**2),negative=np.mean(v<0))
def run():
    d=ROOT/'results/S317';d.mkdir(exist_ok=True)
    for key,fn in [('coverage',survey),('invariance',samples),('finite',atoms),('variance',efficiency)]:
        t=pd.DataFrame(fn())
        t.to_csv(d/f'{key}.csv',index=False)
        if key=='coverage':print(t[['total','rows','columns','matching','spare']].sum().to_dict(),flush=True)
        elif key=='variance':
            print(t.pivot(index=['s','t','unequal','amplitude'],columns='method',values='mse').round(4).to_string())
        else:print(t.to_string(index=False),flush=True)
if __name__=='__main__':run()

