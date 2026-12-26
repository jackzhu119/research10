"""Independent orbit-dimension, finite-law and simulation checks for S310."""
from itertools import product,combinations_with_replacement,permutations,combinations
from math import factorial
from pathlib import Path
from collections import Counter
import sys
import numpy as np
import pandas as pd
from population_spectrum import (simplex,all_simplex,elementary,grouped,cycles,
                    group_power,basis,dual,parts,cost,power_terms)
from spectral_bridge import values
ROOT=Path(__file__).resolve().parents[1]
def states(p,k):
    """Row orbit sums. Reflections remove terms odd in any column."""
    pairs=list(combinations_with_replacement(range(p),2))
    for s in range(k+1):
        for q in combinations_with_replacement(range(p),2*s):
            for w in combinations_with_replacement(pairs,k-s):
                counts=Counter(q)
                for u,v in w:counts.update([u,v])
                if any(i%2 for i in counts.values()):continue
                yield tuple(sorted(w+tuple((i,)for i in q)))
def diff(u,p):
    """Differentiate orbit averages by translations and infinitesimal rotations."""
    out=Counter()
    for row,mult in Counter(u).items():
        a=list(u);a.remove(row)
        for j,num in Counter(row).items():
            b=list(row);b.remove(j)
            def change(new):
                z=tuple(sorted(new))
                return tuple(sorted(a+([z] if z else [])))
            out['t',j,change(b)]+=num*mult
            # Need only the adjacent coordinate planes to generate SO(p).
            for h in [j-1,j+1]:
                if 0<=h<p:
                    out['r',min(h,j),change(b+[h])]+=num*mult*(1 if j<h else -1)
    return {k:v for k,v in out.items()if v}
def independent(v,bucket,mod):
    """One rational-rank lower bound via exact reduction modulo a prime."""
    v={k:w%mod for k,w in v.items()if w%mod}
    while v:
        j=min(v)
        z=v[j]
        if j not in bucket:
            c=pow(z,-1,mod)
            bucket[j]={k:(w*c)%mod for k,w in v.items()}
            return True
        for k,w in bucket[j].items():
            a=(v.get(k,0)-z*w)%mod
            if a:v[k]=a
            else:v.pop(k,None)
    return False
def orbits(p,k):
    piv={};ncols=0;mod=1000003;out=[]
    states0=list(states(p,k))
    for n in range(1,2*k+2):
        for u in states0:
            if len(u)!=n:continue
            ncols+=1
            independent(diff(u,p),piv,mod)
        dim=ncols-len(piv)
        pred=len(basis(k,p,n))
        out.append(dict(p=p,k=k,n=n,variables=ncols,rank_mod=len(piv),upper=dim,
              lower=pred,modulus=mod,match=int(dim==pred)))
        if dim!=pred:raise ValueError(out[-1])
    return out
def finite(k,p=3):
    """All latent lists from one asymmetric, nonzero-mean finite law."""
    z=np.array([[1.,0.,2.],[1.,1.,3.],[0.,-1.,1.],[-2.,1.,3.]])[:,:p]
    prob=np.array([.1,.2,.3,.4])
    x=z-prob@z
    H=(x.T*prob)@x
    rows=[]
    for n in range(k+1,2*k+1):
        index=np.array(list(product(range(len(z)),repeat=n)))
        w=np.prod(prob[index],1)
        a=z[index]
        assert abs(w.sum()-1)<1e-10
        for l in basis(k,p,n):
            h=dual(l);b=grouped(a,a,h)
            ref=np.prod([elementary(H,j)for j in h])
            assert np.isclose(w@b,ref,atol=1e-10)
            rows.append(dict(k=k,n=n,points=len(a),partition='.'.join(str(x)for x in l),
                test='product',reference=ref,estimate=w@b,error=abs(w@b-ref)))
        if n==2*k:
            ref=np.linalg.matrix_power(H,k).trace()
            for name,r in [('Newton',group_power(a,a,k)),('cycle',cycles(a,a,(k,)))]:
                assert np.isclose(w@r,ref,atol=1e-10)
                rows.append(dict(k=k,n=n,points=len(a),partition='power',
                    test=name,reference=ref,estimate=w@r,error=abs(w@r-ref)))
    return rows
def check_lifts(k,p,seed):
    """Symmetric noiseless lift. These two lifts agree even off the diagonal."""
    n=2*k
    r=np.random.default_rng(seed)
    u=r.normal(size=(n,p))
    v=r.normal(size=(n,p))
    z=np.array(list(permutations(range(n))))
    x=u[z];y=v[z]
    a=group_power(x,x,k).mean()
    b=cycles(x,x,(k,)).mean()
    assert np.isclose(a,b,atol=1e-10)
    c=group_power(x,y,k).mean()
    d=cycles(x,y,(k,)).mean()
    assert np.isclose(c,d,atol=1e-10)
    if k==2:
        assert np.isclose(d,values(u,v)[-1],atol=1e-10)
    # Independent enumeration of all (j+1)-subsets validates the n-draw formula.
    simplex_err=0
    for j in range(1,min(n-1,p)+1):
        h=np.array(list(combinations(range(n),j+1)))
        er=abs(all_simplex(u,v,j)-np.mean(simplex(u[h],v[h])))
        simplex_err=max(er,simplex_err)
    assert simplex_err<1e-8
    return dict(k=k,p=p,seed=seed,orders=len(z),clean_product=a,clean_cycle=b,
                 clean_error=abs(a-b),two_product=c,two_cycle=d,two_difference=c-d,
                 subset_error=simplex_err)
def simulate(M,k,seed):
    """Randomly oriented, skewed and heteroscedastic conditional noise."""
    rng=np.random.default_rng(seed)
    p=4;n=2*k
    # Independent latent coordinate variances with unknown mean.
    scales=np.sqrt([1,.65,.3,.14]);H=np.diag(scales**2)
    shift=rng.normal(size=p);v=rng.normal(size=(p,p))*.11
    signals=[];record={}
    for i in range(0,M,2000):
        z=rng.standard_normal(size=(min(2000,M-i),n,p))*scales+shift
        def view():
            a=rng.exponential(size=z.shape)-1
            return z+(a@v)*(.65+.2*z[...,:1]**2)+rng.standard_normal((1,1,p))
        x,y=view(),view()
        for method,d,truth in [
             ('cycle',cycles(x,y,(k,)),np.trace(np.linalg.matrix_power(H,k))),
             ('products',group_power(x,y,k),np.trace(np.linalg.matrix_power(H,k))),
             ('simplex',simplex(x[:,:k+1],y[:,:k+1]),elementary(H,k)),
             ('all_simplex',all_simplex(x,y,k),elementary(H,k))]:
            record.setdefault((method,truth),[]).append(d)
    out=[]
    for (m,r),v in record.items():
        d=np.concatenate(v)
        se=d.std(ddof=1)/np.sqrt(len(d))
        out.append(dict(k=k,draws=len(d),method=m,expected=r,actual=d.mean(),
             se=se,z=(d.mean()-r)/se,sd=d.std(ddof=1),negative=np.mean(d<0)))
    return out
def run():
    dst=ROOT/'results/S310'
    dst.mkdir(exist_ok=True)
    grid=[(p,k)for p in range(1,5)for k in range(1,5)]+[(p,5)for p in range(1,4)]
    a=pd.DataFrame(sum((orbits(*v)for v in grid),[]))
    a.to_csv(dst/'orbits.csv',index=False)
    print('invariant spaces',len(a),a.match.sum(),'largest',a.variables.max(),flush=True)
    b=pd.DataFrame(sum((finite(k)for k in (1,2,3,4)),[]))
    b.to_csv(dst/'populations.csv',index=False)
    print('finite errors',b.error.max(),flush=True)
    c=pd.DataFrame([check_lifts(k,p,845+s)for k in [1,2,3] for p in [1,2,4,7]for s in range(5)])
    c.to_csv(dst/'unique.csv',index=False)
    print('lift and subset errors',c.clean_error.max(),c.subset_error.max(),
          'off-diagonal departure',c.two_difference.abs().max(),flush=True)
    d=pd.DataFrame(sum((simulate(120000,k,4637+k)for k in (1,2,3,4)),[]))
    d.to_csv(dst/'noise.csv',index=False)
    print(d.round(5).to_string(index=False))
if __name__=='__main__':run()

