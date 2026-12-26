"""S336. Brute-force, order-free coefficient solves and masking checks."""
from itertools import permutations,combinations,product
from math import comb
import numpy as np
from scipy.linalg import null_space
import pandas as pd
from order_height import poset,sparse,Height
from guard_linear import guard,visibility,project
from forward_checks import designs
from sequential_minor import compound
from measure_source import ROOT

def masks(n):
    a,b=np.triu_indices(n,1)
    for x in product([False,True],repeat=len(a)):
        K=guard(n,0);K[a,b]=x
        yield K
def obstruction(K):
    n=len(K)
    def good(s):
        for m in range(1,len(s)+1):
            for u in combinations(s,m):
                known=K[list(u)].any(0)
                if known.sum()>=n-1 or known[list(u)].all():return False
        return True
    for m in range(n-1,0,-1):
        if any(good(s)for s in combinations(range(n),m)):return m
    return 0
def brute(K,D):
    n=len(K)
    T=~K&~np.eye(n,dtype=bool)
    use=[]
    for t in range(n):
        q=D[T[:,t]].T
        z=np.linalg.lstsq(q,D[t],rcond=None)[0]
        if np.linalg.norm(q@z-D[t])<1.e-8 and T[t].any():use.append(t)
    for m in range(len(use),0,-1):
        for c in combinations(use,m):
            if all(T[a,b]for a,b in combinations(c,2)):return m
    return 0

def base_maps(K):
    """Formal noise-free mean maps. Every row is a sum of two distinct
    coordinate variables: stimulus effect and arbitrary key-specific mean."""
    n=len(K);p=np.array(list(permutations(range(n))));N=len(p)
    e=np.eye(n)[p]
    V=[e]
    for t in range(n):
        keys=p[:,K[t]]
        if keys.size:
            _,a=np.unique(keys,axis=0,return_inverse=True);a=a.ravel()
        else:a=np.zeros(N,int)
        V.append(np.eye(n)[None,:,t,None]*np.eye(a.max()+1)[a,None,:])
    G=np.concatenate(V,axis=2)
    return G,np.pad(np.eye(n)-1/n,((0,0),(0,G.shape[2]-n)))
def direct(G,P,D,k):
    """All determinant coefficient constraints in the formal effect variables.
    The Gram matrix is formed via Cauchy-Binet, avoiding full expansion."""
    H=null_space(D.T).T;n=len(D)
    if len(H)<k:return False,1.
    Z=H@G
    M=Z[:,None]@Z[None,:].swapaxes(-1,-2)
    Q=compound(M,k).transpose(0,2,1,3)
    r=len(G)*comb(len(H),k)
    B=Q.reshape(r,r)
    A=compound(Z@P.T,k).reshape(r,-1)
    C=compound(P@P.T,k)
    err=np.linalg.norm(C-A.T@np.linalg.lstsq(B,A,rcond=1.e-11)[0])/np.linalg.norm(C)
    assert err<1.e-8 or err>1.e-5
    return bool(err<1.e-8),err

def search():
    for n in [3,4]:
        for idx,K in enumerate(masks(n)):
            T=~K&~np.eye(n,dtype=bool)
            trans=not np.any((T@T)&~T)
            raw=len(sparse(K)[0]);assert raw==obstruction(K)
            G,P=base_maps(K)
            for key,D in designs(n).items():
                if key=='duplicate':continue
                if trans:
                    b=poset(K,D).capacity
                    assert b==brute(K,D)
                else:b=raw if key=='none'else None
                for k in range(1,n):
                    ok,err=direct(G,P,D,k)
                    if b is not None:assert ok==(b>=k),(n,idx,key,k,b,ok)
                    if k==1:
                        try:project(K,np.eye(n),D);sol=True
                        except ValueError as e:
                            if str(e)!='no nonzero trace':raise
                            sol=False
                        assert ok==sol
                    yield dict(n=n,pattern=idx,poset=trans,design=key,raw=raw,budget=b,k=k,
                               coefficient_fit=ok,residual=err)

def exact(n,K,D,kind,key,seed):
    gen=np.random.default_rng(seed);Z=gen.normal(size=(n,3))
    if kind=='arbitrary':
        s,a=sparse(K)
        q=Height(s,a,np.ones(n,bool),np.eye(n),np.empty((0,n)))
    else:q=poset(K,D)
    if not q.capacity:return
    W=gen.normal(size=(n,n))*K
    shift=D@gen.normal(size=(D.shape[1],3))
    H=D@q.conceal
    direct=Z-Z.mean(0)
    vals=np.zeros(3)
    orders=np.array(list(permutations(range(n))))
    x=Z[orders]
    b=np.sin(W@x)+gen.normal(size=(n,3))
    Y=x+b
    # Hide the required direct effects. Every off-diagonal contribution
    # has a visible label. No private order choice enters the shift design.
    alt=Y+(H*K)@x
    residual=alt-H@x
    np.testing.assert_allclose(residual,b+x*q.usable[:,None],atol=5.e-11)
    for k in range(1,min(3,q.capacity)+1):
        target=compound(direct,k)
        L=list(q.slots[:k]);B=np.eye(n)[orders]
        U=B[:,L]-B[:,q.anchor:q.anchor+1]
        R=q.residual[L]
        A=compound(U,k)[:,0]
        def estimate(y):
            return comb(n-1,k)*np.einsum('ti,tj->ij',A,compound(R@y,k)[:,0])/len(orders)
        err=np.linalg.norm(estimate(Y)-target)/np.linalg.norm(target)
        drift=np.max(np.abs(estimate(Y+shift)-estimate(Y)))
        masked=np.max(np.abs(estimate(alt)-target))
        # Nonlinear dependent error amplitudes, conditionally centered.
        # A product of distinct readings has unchanged expectation.
        if n<=4:
            results=[]
            for signs in product([-1.,1.],repeat=n):
                e=np.zeros_like(Y)
                for t in range(n):
                    h=np.sin(e[:,t-1])if t else 0
                    e[:,t]=signs[t]*(1+.2*h+.25*np.cos(x[:,t]))
                results.append(estimate(Y+e))
            innov=np.max(np.abs(np.mean(results,axis=0)-target))
            assert innov<1.e-9
        else:innov=np.nan
        assert max(err,drift,masked)<1.e-9
        one=q.estimate(orders[0],Y[0],k)
        np.testing.assert_allclose(one,comb(n-1,k)*np.outer(A[0],compound(R@Y[0],k)[0]),atol=1.e-10)
        yield dict(n=n,kind=kind,design=key,k=k,capacity=q.capacity,orders=len(orders),
                   relative=err,invariance=drift,mask=masked,innovation=innov)

def assignment():
    for n in [4,5,6]:
        for j,(tag,D)in enumerate(designs(n).items()):
            a=np.arange(n)
            for name,K in [('ordinary',guard(n,0)),('guarded',guard(n,1)),
                ('variable',visibility(a+(a%3==0))),('branch',guard(n,0)|(np.triu((a[:,None]%2)!=(a%2),1)))]:
                yield from exact(n,K,D,name,tag,1235+j+n)
        K=guard(n,0);K[0,2]=True
        yield from exact(n,K,np.empty((n,0)),'arbitrary','none',1235+n)

def run():
    dest=ROOT/'results/S336';dest.mkdir(exist_ok=True)
    a=pd.DataFrame(search())
    a.to_csv(dest/'direct.csv',index=False)
    print(len(a),'solves',a.budget.notna().sum(),'predictions',a.poset.sum(),'poset')
    print(a[a.budget.notna()].groupby(['poset','k']).coefficient_fit.agg(['size','sum']))
    b=pd.DataFrame(assignment());b.to_csv(dest/'assignments.csv',index=False)
    print(len(b),'assignment tests',b[['relative','invariance','mask','innovation']].agg(['count','max']))
    rows=[]
    for n in [5,10,11,12,20,60,72,190,200]:
        for h in [0,1,2,4]:
            for tag,D in designs(n).items():
                q=poset(guard(n,h),D)
                if tag in ['none','constant']:
                    assert q.capacity==max(0,(n-1)//(1+h)-int(tag=='constant'))
                rows.append(dict(n=n,h=h,design=tag,capacity=q.capacity,unavailable=(~q.usable).sum()))
    pd.DataFrame(rows).to_csv(dest/'limits.csv',index=False)
if __name__=='__main__':run()
