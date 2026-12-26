"""S328. Direction-independent checks using saturated response tables."""
from itertools import combinations,permutations,product,combinations_with_replacement
from functools import reduce
from math import comb,gcd
from pathlib import Path
import numpy as np
import pandas as pd
from sequential_minor import explicit,compound
from sequential_checks import response
from pass_capacity import schedule,admissible,steps,loads,transfer,incidence
ROOT=Path(__file__).resolve().parents[1]
def reduce_row(basis,v):
    """Exact integer elimination, nuisance-bearing monomials first."""
    while v:
        lead=max(v)
        if lead not in basis:
            basis[lead]=v
            return
        x=basis[lead]
        if abs(v[lead])==1 and abs(x[lead])==1:
            w=v[lead]*x[lead]
            for a,b in x.items():
                v[a]=v.get(a,0)-w*b
                if not v[a]:del v[a]
        else:
            p=x[lead];q=v[lead]
            v={h:k*p for h,k in v.items()}
            for j,t in x.items():
                v[j]=v.get(j,0)-q*t
                if not v[j]:del v[j]
            if v:
                g=reduce(gcd,v.values())
                if g>1:v={h:k//g for h,k in v.items()}
def saturated(h,d):
    """Independent direct dimension in distinct feature slots.

    A column per feature coordinate. For each permutation and injection of
    those features into d times expand the product of the d means
    z_identity + b_(past,next). A pure-signal linear combination must
    eliminate every coefficient involving any nuisance entry. The number
    of pivots remaining after those columns is the dimension attainable.
    No look-ahead or packing simplification enters the elimination.
    """
    n=len(h);basis={};keys={}
    for pi in permutations(range(n)):
        b=[]
        for t in range(n):
            key=(t,pi[:t],pi[t+1:t+1+h[t]])
            b.append(keys.setdefault(key,n+len(keys)))
        for u in permutations(range(n),d):
            v={}
            for ix in product(*[(pi[j],b[j])for j in u]):
                v[(sum(j>=n for j in ix),ix)]=1
            reduce_row(basis,v)
    return len(basis),sum(key[0]==0 for key in basis)
def test_support(dst):
    a=[]
    for h in [(0,0,0),(1,1,1),(0,1,0),(0,0,0,0),(1,1,1,1),(1,0,0,0),
               (0,1,1,0),(0,1,2,0),(2,2,2,2),(0,0,0,0,0),(1,1,1,1,1),(1,1,2,0,0),(2,2,2,2,2)]:
        q=len(schedule(h));n=len(h)
        for d in range(1,n+1 if n<5 else 4):
            r,m=saturated(h,d)
            assert (m>0)==(d<=q)
            if d<=q:assert m>=comb(n-1,d)
            a.append(dict(n=n,horizons='-'.join(map(str,h)),degree=d,rank=r,pure_signal=m,capacity=q))
    h=pd.DataFrame(a);h.to_csv(dst/'saturated.csv',index=False)
    print('saturated',len(h),'unavailable',(h.pure_signal==0).sum(),flush=True)
def transfer_checks(dst):
    rng=np.random.default_rng(32805)
    rows=[]
    for p in range(2,7):
        for s in range(p-1):
            n=p+s
            if n>9:continue
            D=incidence(n,p)
            U=incidence(n,p+1).T if s else np.zeros((0,1),int)
            assert np.array_equal(D.T@D-U.T@U,(p-s)*np.eye(D.shape[1]))
            for repeat in ([False,True]if s else [False]):
                z=rng.normal(size=(n,n))
                if repeat:
                    z[p:]=z[:s];z[:,p:]=z[:,:s]
                truth=np.linalg.det(z[:p,:p])*np.linalg.det(z[p:,p:])
                y=transfer(z,p)
                np.testing.assert_allclose(y,truth,rtol=1.e-10,atol=1.e-10)
                rows.append(dict(larger=p,smaller=s,overlap=repeat,rows=D.shape[0],columns=D.shape[1],
                            relative_error=abs(y-truth)/(1+abs(truth))))
    t=pd.DataFrame(rows);t.to_csv(dst/'transfers.csv',index=False)
    print('transfer',len(t),t.relative_error.max(),flush=True)
def test_budget(dst):
    a=[]
    for q in range(1,5):
        for part in combinations_with_replacement(range(1,4),q):
            for r in range(2,7):
                n=count=moved=0
                for limits in combinations_with_replacement(range(1,5),r):
                    ok=admissible(part,limits)
                    assert ok==(loads(part,limits)is not None)
                    if ok:
                        v,w=steps(part,limits)
                        assert sum(v)==sum(part)*2
                        assert all(g<=t for g,t in zip(v,limits))
                        moved+=int(len(w)>0)
                    n+=1;count+=int(ok)
                a.append(dict(partition='-'.join(map(str,part[::-1])),q=q,passes=r,
                            cases=n,feasible=count,require_transfer=moved))
    z=pd.DataFrame(a);z.to_csv(dst/'flow.csv',index=False)
    print(z[['cases','feasible','require_transfer']].sum().to_dict(),flush=True)
def three_passes(dst):
    """e3 from three separate guarded second-minor estimates, no third minors."""
    r=np.random.default_rng(32806)
    n=5
    Z=r.normal(size=(n,3))
    A=Z-Z.mean(0)
    true=(compound(A,3)**2).sum()
    combos=list(combinations(range(n),2))
    # C2 rows (0,1),(0,2),(1,2) and columns similarly. Reversing both
    # to cofactor order and applying signs gives the same determinant.
    for_trials=[]
    for j in range(3):
        pos=[]
        sh=r.normal(size=(n,3))*.15
        for pi in permutations(range(n)):
            p=np.array(pi)
            y=response(p,Z,'anticipation',sh)
            pos.append(explicit(p,y,2,1))
        for_trials.append(np.stack(pos))
    values=np.zeros((120,120,120))
    for group in combinations(range(n),3):
        a,b,c=[f[:,combos.index(u),:]for u,f in zip(combinations(group,2),for_trials)]
        v=np.cross(a[:,None],b[None,:])
        values+=v@c.T
    np.testing.assert_allclose(values.mean(),true,rtol=1.e-9,atol=1.e-9)
    t=dict(n=n,k=3,h=1,passes=3,capacity=2,orders=values.size,true_value=true,
        average=values.mean(),sd=values.std(),relative_sd=values.std()/true)
    pd.DataFrame([t]).to_csv(dst/'three_passes.csv',index=False)
    print('three passes',t)
if __name__=='__main__':
    dst=ROOT/'results/S328';dst.mkdir(exist_ok=True)
    test_support(dst);transfer_checks(dst);test_budget(dst);three_passes(dst)

