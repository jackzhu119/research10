"""S324. Exact span checks from polynomial products and constrained derivatives."""
from itertools import combinations,combinations_with_replacement,product
from collections import Counter
from pathlib import Path
from math import comb
import numpy as np
import pandas as pd
import flint
from directional_degree import indices,fit,actual
from design_area import contexts
from context_estimator import grid

ROOT=Path(__file__).resolve().parents[1]
def imat(X):
    return flint.fmpz_mat(np.asarray(X).astype(int).tolist())
def rank(a):
    return imat(a).rank() if len(a)else 0
def mul(forms):
    """Polynomial in monomial coordinates with integer coefficients."""
    a={():1}
    for x in forms:
        b=Counter()
        for h,f in a.items():
            for j,y in enumerate(x):
                if y:b[tuple(sorted((*h,j)))]+=f*int(y)
        a=b
    return a
def kernel(M,q):
    if len(M)==0:return np.eye(q,dtype=int)
    v,h=imat(M).nullspace()
    return np.array([[int(v[i,j])for i in range(q)]for j in range(h)],int).reshape(h,q)
def homogeneous(blocks,d):
    """Compare distinct-event polynomial span and every mixed derivative."""
    q=blocks[0].shape[1]
    m=len(blocks)
    mono=list(combinations_with_replacement(range(q),d))
    rows=[];eqns=set()
    for a in combinations(range(m),d):
        for v in product(*(blocks[i]for i in a)):
            h=mul(v)
            rows.append([h.get(z,0)for z in mono])
    R=rank(rows)
    for s in range(d):
        for delete in combinations(range(m),s):
            ns=kernel([x for i,v in enumerate(blocks)if i not in delete for x in v],q)
            # degree s+1 derivatives must vanish as polynomials in base point
            for dirs in combinations_with_replacement(range(len(ns)),s+1):
                diff=ns[list(dirs)]
                if not len(diff):continue
                h=mul(diff)
                for base in combinations_with_replacement(range(q),d-s-1):
                    row=[]
                    for term in mono:
                        missing=Counter(term)
                        fac=1
                        for j in base:
                            fac*=missing[j];missing[j]-=1
                        # apply all derivative orders by polarization
                        rest=tuple(sorted(missing.elements()))
                        from math import factorial
                        fac=0 if not fac else fac*h.get(rest,0)
                        if fac:
                            for v in missing.values():fac*=factorial(v)
                        row.append(fac)
                    if any(row):eqns.add(tuple(row))
    E=sorted(eqns)
    D=len(mono)-rank(E)
    if E and rows:
        v=imat(E)*imat(rows).transpose()
        assert not any(v.entries())
    assert R==D
    return dict(degree=d,monomials=len(mono),products=len(rows),span=R,directional=D,constraints=len(E))
def vector_cases(dst):
    rng=np.random.default_rng(32403)
    rows=[]
    for m,q,reps in [(3,3,8),(4,3,12),(5,4,10),(6,4,8)]:
        for j in range(reps):
            b=[rng.integers(-1,2,size=(1+(j+i)%2,q))for i in range(m)]
            if j%3==0:b[-1]=b[0]
            if j%4==0:b[1][:]=0
            if j%5==0:
                for h in b:h[:,-1]=0
            for d in range(1,min(5,m+1)+1):
                z=homogeneous(b,d)
                rows.append(dict(events=m,parameters=q,design=j,**z))
    t=pd.DataFrame(rows)
    t.to_csv(dst/'polynomials.csv',index=False)
    print('polynomial dimensions',len(t),(t.span==0).sum(),(t.span==t.monomials).sum(),flush=True)
def minors(A,k):
    return np.array([[int(imat(A[np.ix_(a,b)]).det()) for b in combinations(range(A.shape[1]),k)]
                            for a in combinations(range(len(A)),k)],int)
def test_design(A,C,k,full=True):
    m=len(A)
    base=rank(A);r=rank(C)
    assert r>=k and rank(np.vstack([A,C]))==base
    keep={}
    def deficit(h):
        if h not in keep:
            Z=np.delete(A,h,axis=0)
            t=rank(Z);keep[h]=(base-t,rank(np.vstack([Z,C]))-t)
        return keep[h]
    worst=None
    for s in range(1,2*k):
        for h in combinations(range(m),s):
            l=deficit(h)[1]
            if 2*min(k,l)>s:
                worst=(s,l);break
        if worst is not None:break
    good=[j for j,h in enumerate(combinations(range(m),k))if deficit(h)[0]==0]
    D=minors(A,k);B=minors(C,k)
    a=D[good]
    first=rank(a)==rank(np.vstack([a,B]))
    assert first==(worst is None)
    direct=np.nan;nd=0;rank_full=np.nan
    if full:
        mask=np.array([sum(1<<i for i in v)for v in combinations(range(m),k)])
        x,y=np.nonzero((mask[:,None]&mask[None,:])==0)
        # all ordered products of disjoint minors, without the deletion check
        raw=(D[x,:,None]*D[y,None,:]).reshape(len(x),-1)
        target=(B.T@B).reshape(1,-1)
        nd=len(raw);rank_full=rank(raw)
        direct=rank_full==rank(np.vstack([raw,target]))
        assert direct==first
    partition=False
    if first:
        for s in range(r,len(A)//2+1):
            for h in combinations(range(m),s):
                if deficit(h)[1]==0 and deficit(tuple(i for i in range(m)if i not in h))[1]==0:
                    partition=True;break
            if partition:break
    return dict(events=m,dimension=base,target=r,k=k,loss_size=worst[0]if worst else 0,
       loss=worst[1]if worst else 0,possible=first,complement_sets=len(good),wedge_span=rank(a),
       ordered_products=nd,product_rank=rank_full,product_pass=direct,two_full=partition)
def designs(dst):
    rng=np.random.default_rng(32404)
    rows=[]
    for k in [2,3,4]:
        for m,d,s in [(2*k,k,9),(2*k,k+1,8),(2*k+1,k+1,16),(2*k+2,k+2,8)]:
            for j in range(s):
                while True:
                    X=rng.integers(-2,3,size=(m,d))
                    if j%4==0:X[-1]=X[0]
                    if j%4==1:X[:m-2,-1]=0
                    if j%4==2:X[:m-1,-1]=0
                    if rank(X)==d:break
                T=np.eye(d,dtype=int)
                if j%3==1:T=T[:k]
                elif j%3==2:T=X[:k] if rank(X[:k])==k else T
                q=test_design(X,T,k,True)
                rows.append(dict(design=j,group='integer',**q))
    for k,s,t in [(2,2,3),(2,3,3),(3,2,3)]:
        A,C=contexts(*grid(s,t))
        if s*t<=6:
            a=test_design(A.astype(int),np.rint(C*(s*t)).astype(int),k,False)
            rows.append(dict(design=0,group=f'grid-{s}-{t}',**a))
    h=pd.DataFrame(rows);h.to_csv(dst/'minor.csv',index=False)
    print(h.groupby('k').agg(n=('events','size'),pass_design=('possible','sum'),partition=('two_full','sum')).to_string(),flush=True)
def estimates(dst):
    """Nonlinear law check by summing over every vector-event realization."""
    rng=np.random.default_rng(32405)
    rows=[]
    for k in [2,3,4]:
        # A Vandermonde design with r=k+1, m=2k+1. Any deletion of k
        # rows keeps full rank, no two full fits. Rescale columns by QR.
        m=2*k+1
        a=np.vander(np.linspace(-1,1,m),k+1)
        A=np.linalg.qr(a)[0];C=np.eye(k+1)
        H=fit(A,C,k)
        z=rng.normal(size=(k+1,k+1))
        u=rng.uniform(.15,.85,size=m)
        v=rng.normal(size=(m,k+1))
        laws=np.array(list(product([0,1],repeat=m)))
        P=np.where(laws,u,1-u).prod(1)
        Y=A@z+(laws-u)[:,:,None]*v
        t=H(Y);truth=actual(z,k)
        np.testing.assert_allclose(P@t,truth,rtol=5.e-10)
        rows.append(dict(type='integer_nodes_qr',k=k,events=m,terms=len(H.selected),law_size=len(t),
           residual=H.residual,true_value=truth,estimate=P@t,variance=P@((t-truth)**2)))
    for k in (2,3,4):
        # The initial K3,3 order-three fit failed (S326). For k>=3
        # use a connected graph with two bundles of k+1 parallel edges.
        if k==2:A,C=contexts(*grid(3,3))
        else:A,C=contexts(np.zeros(2*k+2),np.repeat([0,1],k+1))
        H=fit(A,C,k)
        z=rng.normal(size=(A.shape[1],5))
        t=H(A@z);truth=actual(C@z,k)
        np.testing.assert_allclose(t,truth,rtol=5.e-9)
        rows.append(dict(type='grid3'if k==2 else'two_bundles',k=k,events=len(A),terms=len(H.selected),law_size=1,
                residual=H.residual,true_value=truth,estimate=t,variance=0.))
    t=pd.DataFrame(rows);t.to_csv(dst/'values.csv',index=False)
    print(t.to_string(index=False),flush=True)
if __name__=='__main__':
    dst=ROOT/'results/S324';dst.mkdir(exist_ok=True)
    vector_cases(dst);designs(dst);estimates(dst)

