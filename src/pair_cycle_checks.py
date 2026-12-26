"""S351. Numerical rank, minimum norm and deletion tests of cycle designs."""
from collections import Counter
from itertools import combinations,product
import numpy as np
import pandas as pd
from scipy.linalg import null_space
from pair_cycles import (cycles,rotation,components,feature,signs,separated,certify,
        factor,shortest,schedule,words)
from transition_design import ROOT,reads,transitions,projection

def explicit(x):
    # Build every indicator for a proper margin on unique rows. Repeated
    # counts change the norm problem but not the unique-cell nullity.
    n=x.shape[1]
    A=[]
    for j in range(n):
        row=np.delete(x,j,axis=1)
        _,z=np.unique(row,axis=0,return_inverse=True)
        z=z.ravel()
        A.append(np.eye(z.max()+1)[z])
    return np.hstack(A)
def check(x,s):
    f=factor(x,s)
    ok=separated(x);r,inv,c=np.unique(x[ok],axis=0,return_inverse=True,return_counts=True)
    if not len(r):assert not f.products;return 0,0.
    inv=inv.ravel()
    H=explicit(r)*np.sqrt(c[:,None])
    E=H@H.T
    vals,V=np.linalg.eigh(E)
    assert np.all((abs(vals)<1.e-8)|(vals>1.e-6))
    Q=V[:,abs(vals)<1.e-8]
    assert Q.shape[1]==f.products
    y=np.sqrt(c)*feature(r);u=Q@(Q.T@y)
    if not f.products:assert f.w is None;return 0,0.
    est=np.zeros(len(x));est[ok]=(u/(u@y)/np.sqrt(c))[inv]
    certify(x,f.w)
    err=abs(est-f.w).max()
    assert err<1.e-9
    return f.products,err

def full(s,k):
    e=sum((list(u)for u in components(s)),[])
    return np.array(list(product(e,repeat=k))).reshape(-1,2*k)
def sweep(rng):
    for sizes,k in [([4],2),([2,2],2),([2,3],2),([3,3],2),([2,2,2],2),
                    ([2,2,3],2),([2,2],3),([3,3],3),([2,2,2],3)]:
        s=rotation(sizes);x=full(s,k)
        x=x[separated(x)]
        if not len(x):
            assert factor(full(s,k),s).w is None;continue
        for j in range(10):
            cnt=rng.integers(1,4,len(x))
            cnt[rng.choice(len(x),j*len(x)//18,replace=False)]=0
            t=np.repeat(x,cnt,axis=0)
            if j%3==1:
                # Deliberately complete at least one product when possible.
                if len(sizes)>=k:
                    extra=np.array(list(product(*components(s)[:k]))).reshape(-1,k*2)
                    t=np.vstack([t,extra])
            z,err=check(t,s)
            yield dict(sizes='-'.join(map(str,sizes)),order=k,case=j,records=len(t),
                     products=z,max_error=err)
def erasure(rng):
    # All 2^16 submodels of the first product, by direct SVD of the
    # relevant indicator design. Also all up to 3 window deletions of
    # the shortest nontrivial 2- and 3-component designs, by product.
    s=rotation([2,2]);x=np.array(list(product(*components(s)))).reshape(-1,4)
    H=explicit(x)
    support=0
    for code in range(1,1<<16):
        mask=(code>>np.arange(16))&1
        rank=np.linalg.matrix_rank(H[mask>0],tol=1.e-8)
        good=rank<mask.sum()
        assert good==(code==65535);support+=int(good)
    yield dict(test='all_partial_products',m=2,d=2,k=2,windows=16,dropped=-1,tests=65536,feasible=support)
    for m in [2,3]:
        s=rotation([2]*m);v=words(schedule(m,2,2),2)
        for e in range(m+1):
            n=count=0
            for a in combinations(range(len(v)),e):
                f=factor(np.delete(v,list(a),axis=0),s)
                n+=1;count+=int(f.w is not None)
            assert (count==n)==(e<m)
            assert count==n-(16**m if e==m else 0)
            yield dict(test='all_losses',m=m,d=2,k=2,windows=len(v),dropped=e,tests=n,feasible=count)
def generated(rng):
    for m,d,k in [(2,2,2),(3,2,2),(2,3,2),(4,3,2),(4,2,3),(3,2,3),(3,3,3),(4,2,4),(5,2,4),(5,2,5)]:
        for r in [0,m-1,m,2*m]:
            s=rotation([d]*m)
            y=schedule(m,d,k,r,seed=int(rng.integers(100000)))
            x=words(y,k);n=len(x);f=factor(x,s)
            assert n==shortest(m,d,k,r) and separated(x).all()
            assert np.array_equal(x,np.hstack([np.vstack([y,y[:k-1]])[j:j+n]for j in range(k)]))
            assert set(Counter(map(tuple,y)).values())=={n//(2*m*d)}
            assert f.products==m and f.min_losses==n//(2*d)**k>r
            np.testing.assert_allclose(f.w,(2**k/n)*signs(x),atol=1.e-12)
            certify(x,f.w)
            signal=rng.normal();z=signal*feature(x)
            for i in range(2*k):
                c=np.unique(np.delete(x,i,axis=1),return_inverse=True,axis=0)[1].ravel()
                z+=rng.normal(size=c.max()+1)[c]
            err=abs(f.w@z-signal)
            assert err<1.e-9
            # Attack all products except the last remaining window
            # of a selected cell, then remove that one as well.
            by={}
            for j,row in enumerate(x):
                g=row[0]//d
                if g not in by:by[g]=row
            kill=[j for j,row in enumerate(x)if np.array_equal(row,by[row[0]//d])]
            assert len(kill)==f.min_losses
            assert factor(np.delete(x,kill,axis=0),s).w is None
            assert factor(np.delete(x,kill[:-1],axis=0),s).w is not None
            yield dict(m=m,d=d,k=k,losses=r,windows=n,displays_linear=n+k-1,products=f.products,
                       min_losses=f.min_losses,cost=n*(f.w@f.w),error=err)
def derive(t):
    names={a:j for j,a in enumerate(sorted(t.rel.unique()))}
    z=t[['rel','irr']].drop_duplicates()
    a={names[u]:names[v]for u,v in z.to_numpy()if u!=v}
    assert len(a)==len(names) and len(z)==len(names)*2
    return np.array([a[j]for j in range(len(a))])
def published():
    for name,t in reads():
        if name.startswith('sro'):continue
        x,p,j=transitions(t,1)
        assert np.all(separated(x))
        valid=(t.Correctness==1)&(t.ReactionTime>0)
        for cond,q in (t.groupby('Condition')if 'Condition'in t else [(0,t)]):
            s=derive(q)
            for key,good in [('all',np.ones(len(j),bool)),('rt',valid.to_numpy()[j]&valid.to_numpy()[j-1])]:
                keep=np.isin(j,q.index)&good
                f=factor(x[keep],s)
                w=projection(x[keep],3)[0]
                assert (w is not None)==(f.w is not None)
                diff=0.
                if w is not None:
                    diff=abs(w-f.w).max()
                    assert diff<1.e-8
                    certify(x[keep],w)
                counts=[]
                for h in np.unique(p[keep]):
                    t0=x[keep&(p==h)]
                    z=factor(t0,s)
                    m=projection(t0,3)[0]
                    assert (m is not None)==(z.w is not None)
                    if m is not None:
                        diff=max(diff,abs(m-z.w).max());assert diff<1.e-8
                    counts.append(z.products)
                c=cycles(s)
                yield dict(study=name,menu=cond,sizes='-'.join(map(str,sorted(map(len,c)))),metric=key,
                      people=len(counts),individual=sum(a>0 for a in counts),pooled_products=f.products,
                      min_losses=f.min_losses,informative=f.informative,trials=keep.sum(),max_error=diff)
def run():
    out=ROOT/'results/S351';out.mkdir(exist_ok=True)
    g=np.random.default_rng(1226351)
    for name,items in [('rank',sweep(g)),('loss',erasure(g)),('design',generated(g)),('published',published())]:
        a=pd.DataFrame(items);a.to_csv(out/(name+'.csv'),index=False)
        if name=='published':print(a[a.study.isin(['letter2B','picture'])].to_string(index=False))
        elif name=='loss':print(a.to_string(index=False))
        else:print(name,len(a),'error',a['max_error'if name=='rank'else 'error'].max())
if __name__=='__main__':run()
