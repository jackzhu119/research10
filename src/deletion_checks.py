"""S315. Independent discrete, design-rank, and uncertainty checks."""
from itertools import combinations,product
from pathlib import Path
from math import comb
import numpy as np
import pandas as pd
from design_area import (check,certificate,exterior,pairs,rank,split,loss,
        actual,prepare,evaluate,contexts)

ROOT=Path(__file__).resolve().parents[1]
def tensor(A,C):
    """Can the quadratic in all 2-minors be assembled from disjoint factors?"""
    W=exterior(A)
    L=exterior(C)
    target=L.T@L
    P=pairs(len(A))
    u=[np.outer(W[i],W[j]).ravel()for i,a in enumerate(P)for j,b in enumerate(P)if not set(a)&set(b)]
    if not u:return False
    X=np.asarray(u)
    return rank(np.vstack([X,target.ravel()]))==rank(X)
def designs():
    r=np.random.default_rng(33015)
    b=np.array(list(product(range(2),repeat=3))[1:])
    for m in range(3,8):
        for I in combinations(range(len(b)),m):
            A=b[list(I)]
            if rank(A)<3:continue
            for C in (np.eye(3,dtype=int),np.array([[1,-1,0],[0,1,-1]])):
                yield 'binary3',A,C
    for d in range(2,6):
        for j in range(50):
            n=int(r.integers(d+1,d+5))
            A=r.choice([-1,0,1],size=(n,d),p=[.2,.6,.2])
            if j%4==0:A[-1]=A[0]
            if j%5==0:A[-2]=A[1]
            C=np.eye(d,dtype=int) if j%3==0 else r.integers(-1,2,(2,d))
            if rank(C)<2:continue
            yield 'short',A,C

def survey():
    out=[];r=np.random.default_rng(31525)
    for k,(kind,A,C)in enumerate(designs()):
        ok,w=check(A,C)
        exact,s=certificate(A,C)
        feasible=tensor(A,C)
        assert ok==exact==feasible,(A,C,w,s)
        item=dict(design=k,family=kind,obs=len(A),design_rank=rank(A),target_rank=rank(C),
             delete=ok,series=exact,disjoint_tensor=feasible,blocks=split(A,C)is not None)
        if not ok:
            item.update(witness=len(w),lost=loss(A,C,w))
        else:
            assert w is None
            f=prepare(A,C)
            theta=r.normal(size=(A.shape[1],4))
            actual0=actual(C@theta);t=evaluate(f,A@theta)
            assert np.isclose(t,actual0,atol=1e-9)
            item.update(terms=len(f),error=abs(t-actual0))
        out.append(item)
    return pd.DataFrame(out)
def examples():
    first=np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,1],[1,2,3]])
    fail=np.array([[1,0,0],[0,1,0],[1,1,0],[0,0,1],[0,0,1]])
    assert all(loss(fail,np.eye(3),[i])==0 for i in range(len(fail)))
    for name,A,C in [('five',first,np.eye(3)),('triple_failure',fail,np.eye(3)),
       ('nuisance',np.array([[1,0,1],[0,1,1],[1,1,1],[1,2,1],[-2,1,1]]),np.eye(3)[:2]),
       ('incomplete',np.array([[1,0],[1,0],[0,1]]),np.eye(2))]:
        yield name,A,C
def finite():
    r=np.random.default_rng(1725)
    for name,A,C in examples():
        q,fail=check(A,C)
        u=dict(design=name,observable=q,split=split(A,C)is not None,
               deleted=len(fail)if fail is not None else None,
               loss=loss(A,C,fail)if fail is not None else None)
        if q:
            n=len(A);p=4
            f=prepare(A,C);theta=r.normal(size=(A.shape[1],p))
            expected=actual(C@theta)
            prob=np.linspace(.12,.76,n)
            a=np.array(list(product([0.,1.],repeat=n)))
            weight=np.prod(np.where(a,prob,1-prob),axis=1)
            assert np.isclose(weight.sum(),1)
            errors=(a-prob)[:,:,None]*r.normal(size=(n,p))
            measured=A@theta+errors
            values=evaluate(f,measured)
            plain=actual((C@np.linalg.pinv(A))@measured)
            estimate=weight@values
            assert np.isclose(estimate,expected,atol=1e-10)
            u.update(points=len(a),expected=expected,estimate=estimate,absolute=abs(estimate-expected),
                     plugin=weight@plain,variance=weight@(values-expected)**2)
        yield u
def grids():
    r=np.random.default_rng(2675)
    for s,t in [(2,2),(2,3),(3,3),(3,4)]:
        a=np.repeat(np.arange(s),t);b=np.tile(np.arange(t),s)
        A,C=contexts(a,b)
        possible,u=check(A,C)
        seed=r.normal(size=(A.shape[1],4))
        item=dict(rows=s,cols=t,events=len(A),observed=rank(C),common=(s-1)*(t-1),possible=possible,
            witness=len(u)if u is not None else None)
        if possible:
            fit=prepare(A,C)
            expected=actual(C@seed)
            noise=[r.exponential(size=(300,len(A),4))-1 for _ in range(20)]
            for scales in [0.,1.,5.]:
                z=seed.copy();z[s*t:]*=scales
                assert np.isclose(actual(C@z),expected)
                v=[];w=[]
                for eta in noise:
                    y=A@z+eta*.45
                    v.extend(evaluate(fit,y))
                    w.extend(actual(C@np.linalg.pinv(A)@y))
                p=np.asarray(v);se=p.std(ddof=1)/np.sqrt(len(p))
                yield dict(**item,context=scales,draws=len(p),estimate=p.mean(),sd=p.std(ddof=1),
                       truth=expected,se=se,plugin=np.mean(w),error_sd=(p.mean()-expected)/se)
        else:yield item
def run():
    d=ROOT/'results/S315';d.mkdir(exist_ok=True)
    v=survey()
    v.to_csv(d/'designs.csv',index=False)
    print('cases',len(v),'feasible',v.delete.sum(),'without split',(v.delete&~v.blocks).sum(),
         'max reconstruction error',v.error.max(),flush=True)
    e=pd.DataFrame(finite())
    e.to_csv(d/'finite.csv',index=False)
    print(e.round(7).to_string(index=False),flush=True)
    h=pd.DataFrame(grids())
    h.to_csv(d/'grids.csv',index=False)
    print(h.round(4).to_string(index=False))
if __name__=='__main__':run()

