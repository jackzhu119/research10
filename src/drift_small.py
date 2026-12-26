"""S303. An explicit drift-invariant estimator on a three by three panel.

For three trials with only three measurements, collision-free
estimation of F is impossible. A term may use a single observation
twice if the biases cancel in the full expression. Solve for a sparse
orbit combination in the larger homogeneous space. The coefficient
identity is checked over the rationals. The rule here uses moments
through order two in each cell, so its variance may require fourth
moments even at the null. No minimum-variance property is asserted.
"""
from functools import lru_cache
from collections import Counter
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
import sympy as sy
from drift_rank import system,rank

@lru_cache(None)
def recipe():
    M,v,keys,_=system(3,3,True,False)
    keep=[i for i,(a,b)in enumerate(keys)if max(Counter(zip(a,b)).values())<=2]
    W=M[:,keep]
    sol,params=W.gauss_jordan_solve(v)
    sol=sol.subs(dict.fromkeys(params,0))
    assert W*sol==v and W.cols==190 and len(params)==3
    return tuple((keys[i][0],keys[i][1],s)for i,s in zip(keep,sol)if s)

@lru_cache(None)
def stencil():
    coeff=Counter()
    for a,b,s in recipe():
        for v in permutations(range(3)):
            for r in permutations(range(3)):
                m=tuple(3*r[j]+v[i]for i,j in zip(a,b))
                key=tuple(sorted(m[:2])+sorted(m[2:]))
                coeff[key]+=s/36
    q=sorted((k,v)for k,v in coeff.items()if v)
    return np.array([k for k,v in q]),np.array([float(v)for k,v in q])

def small(x):
    x=np.asarray(x,float)
    if x.shape[-3:-1]!=(3,3) or x.shape[-1]<3:raise ValueError('3 x 3 panel')
    x=x-x.mean(-1,keepdims=True)
    a=(x-x.mean(-2,keepdims=True)).reshape(x.shape[:-3]+(9,x.shape[-1]))
    idx,w=stencil()
    u=(a[...,idx[:,0],:]*a[...,idx[:,1],:]).sum(-1)
    v=(a[...,idx[:,2],:]*a[...,idx[:,3],:]*a[...,idx[:,4],:]).sum(-1)
    return (u*v)@w

def run():
    from gain_orientation import residual,fifth
    out=Path(__file__).resolve().parents[1]/'results/S303'
    pd.DataFrame([dict(rows=''.join(map(str,a)),repeats=''.join(map(str,b)),weight=str(s))
            for a,b,s in recipe()]).to_csv(out/'border.csv',index=False)
    rng=np.random.default_rng(330303)
    x=rng.normal(size=(50,3,3,4))
    np.testing.assert_allclose(small(x),small(x+3*rng.normal(size=(50,3,1,4))),atol=1.e-12)
    # A full law of independent two-point skewed vector perturbations
    # with arbitrary covariance directions and per-occasion item biases.
    from itertools import product
    vals=[]
    for k in (3,4,6):
        z=rng.normal(size=(3,k))
        d=rng.normal(size=(3,3,k))
        bump=rng.normal(size=(3,1,k))
        e=np.array(list(product((-1,2),repeat=9))).reshape(-1,3,3,1)
        p=np.prod(np.where(e>0,1/3,2/3),axis=(1,2,3))
        y=small(z+e*d+bump)
        a=fifth(residual(z))
        np.testing.assert_allclose(p@y,a,atol=2.e-12)
        vals.append(dict(K=k,support=len(e),target=a,expected=p@y,error=abs(a-p@y)))
    pd.DataFrame(vals).to_csv(out/'border_check.csv',index=False)
    print(len(recipe()),len(stencil()[1]),max(r['error']for r in vals))
if __name__=='__main__':run()
