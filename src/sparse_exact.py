"""Exact reference implementation for small max-norm sparse panels.

For a fixed set of permitted shifts in every row, columns b must
satisfy b_j-b_l >= Y_tj-Y_tl - 2d for every i.e. unshifted j, any l,
and each row t. Indeed the row maximum outside the permitted set,
after column offsets, must be at most the row minimum over all items
plus 2d. This condition is sufficient: choose the row offset midway
between those two bounds and use allowed positive shifts to remove
excess. The difference constraints admit a solution iff every cycle
has nonpositive total weight. Thus optimize over support sets and
take half the smallest achievable maximum mean cycle weight. Enumerate
simple cycles only on small graphs, intended as an independent check.
"""
from itertools import permutations,combinations,product
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sparse_sign import fit,contrast,margin
out=Path(__file__).resolve().parents[1]/'results/S297'
@lru_cache(None)
def layouts(t,k,s):
    a=np.array(list(combinations(range(k),s)))
    u=np.array(list(product(range(len(a)),repeat=t)))
    keep=np.ones((len(u),t,k),bool)
    keep[np.arange(len(u))[:,None,None],np.arange(t)[:,None],a[u]]=False
    loops=[]
    for m in range(2,k+1):
        for z in combinations(range(k),m):
            for v in permutations(z[1:]):
                h=np.array([z[0],*v]);loops.append((h,np.roll(h,1)))
    return keep,loops

def exact(x,s=1):
    X=np.asarray(x,float)
    if X.ndim==2:return exact(X[None],s)[0]
    b,t,k=X.shape
    m,z=layouts(t,k,s)
    # Run small blocks for an independent reference.
    y=X[:,:,:,None]-X[:,:,None,:]
    v=np.max(np.where(m[None,:,:,:,None],y[:,None],-np.inf),axis=2)
    opt=np.zeros(v.shape[:2])
    for i,j in z:opt=np.maximum(opt,v[:,:,i,j].mean(-1))
    return opt.min(1)/2

def evaluate():
    rng=np.random.default_rng(26297)
    rows=[]
    for t,k,s,n,chunk in [(2,3,1,500,200),(3,3,1,3**9,100),(4,3,1,3000,100),(5,3,1,1000,50),
                      (3,4,1,3000,40),(4,4,1,500,25),(3,5,2,600,12),(4,5,2,120,3),(3,6,2,80,3)]:
        X=(np.array(list(product([-1,0,1],repeat=9))).reshape(-1,3,3)if (t,k)==(3,3)
              else rng.integers(-3,4,size=(n,t,k)))
        for mode in ('arbitrary','oriented'):
            if mode=='oriented':
                pos=np.argsort(rng.random((n,t,k)),axis=-1)[:,:,:s]
                V=np.zeros((n,t,k))
                np.put_along_axis(V,pos,rng.integers(1,6,size=pos.shape),axis=-1)
                X=V+rng.normal(size=(n,t,1))+rng.normal(size=(n,1,k))
                np.testing.assert_allclose(contrast(X,s),margin(V,s)/2,atol=1.e-12)
            ref=np.concatenate([exact(y,s)for y in np.array_split(X,max(1,len(X)//chunk))])
            a=fit(X,s);b=a.distance
            u=np.max(np.abs(X-a.fitted()),axis=(1,2))
            assert (np.count_nonzero(a.shift,axis=-1)<=s).all()
            assert (a.shift>=0).all()
            assert (ref<=b+1.e-10).all()and (b<=(3-2/t)*ref+1.e-10).all()and (u<=b+1.e-10).all()
            gap=np.divide(b,ref,out=np.zeros_like(b),where=ref>1.e-10)
            rows.append(dict(T=t,K=k,s=s,mode=mode,panels=len(X),patterns=len(layouts(t,k,s)[0]),
                feasible=np.sum(ref<1.e-10),max_ratio=gap.max(),theory=3-2/t,
                max_violation=np.maximum.reduce([b-(3-2/t)*ref,ref-b,u-b]).max()))
    t=pd.DataFrame(rows);t.to_csv(out/'enumeration.csv',index=False)
    print(t[t['mode']=='arbitrary'].round(6).to_string(index=False))
    print(t.panels.sum(),int((t.panels*t.patterns).sum()),t.max_violation.max())
if __name__=='__main__':evaluate()
