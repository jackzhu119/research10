"""S369. Independent pattern, integer and permutation checks."""
from itertools import permutations,product
from math import factorial,comb
from fractions import Fraction
import numpy as np
import pandas as pd
from measure_source import ROOT
from orbit_lift import graph,plan,partitions,clean,apply,basis,gram,labeled
from spectral_bridge import center

def arrangement(n,k,t):
    # Integers, zero column means, repeated levels. Distinct arrangements
    # have identical multiplicities. This enumerates the FULL permutation law.
    ix=np.arange(n);v=np.arange(1,k+1)
    if t==0:e=(ix<1)*n-1
    if t==1:e=ix%3-(ix%3).mean()
    if t==2:e=(ix<n//2)*n-n//2
    if t==3:e=(ix%2)*n-n//2
    e=np.rint(e*(n if t==1 else 1)).astype(np.int64)
    z=np.array(sorted(set(permutations(e))))[:,:,None]*v[None,None,:]
    assert (z.sum(1)==0).all()
    return z
def grams(x,y):
    return {(u,v):a@b.swapaxes(-1,-2)for u,a in enumerate((x,y))for v,b in enumerate((x,y))}
def direct(z,G):
    a=[]
    for u,v,i,j in z:a.extend([G[u,v],[3,i,j]])
    return np.einsum(*a,[3],optimize=False)
def enumerations():
    rng=np.random.default_rng(369)
    for n,k in [(3,2),(4,3),(5,3),(6,2)]:
        for h in range(3):
            M=rng.integers(-1,2,(n,k),dtype=np.int64);M[-1]=-M[:-1].sum(axis=0)
            E=arrangement(n,k,h);F=arrangement(n,k,h+1)[:,:,::-1]
            if h==2:M*=0
            if h==0:F=E
            x=M+np.repeat(E,len(F),axis=0);y=M+np.tile(F,(len(E),1,1))
            G=grams(x,y)
            for g in G.values():
                assert int(np.max(abs(g)))**3*n**3<2**62
            cache={}
            for order in [(1,),(2,),(1,1),(3,),(2,1),(1,1,1)]:
                if sum(order)*2>n+1:continue
                T=M.T@M
                c=Fraction(1)
                for a in order:c*=Fraction(int(np.trace(np.linalg.matrix_power(T,a))),n**a)
                for kind in ['all','first']:
                    z=Fraction(0)
                    terms=plan(n,order,kind)
                    for key,v in terms:
                        if key not in cache:cache[key]=sum(map(int,direct(key,G)))
                        z+=v*cache[key]/len(x)
                    assert z==c,(n,k,h,kind,order,z,c)
                    yield dict(n=n,k=k,pattern=h,target='-'.join(map(str,order)),rule=kind,
                          pairs=len(x),permutations=factorial(n)**2,terms=len(terms),
                          expected=str(z),truth=str(c))
def tensor(pi,n):
    d=sum(map(len,pi))
    a=np.indices((n,)*d,dtype=int)
    r=np.ones((n,)*d,float)
    for b in pi:
        for j in b[1:]:r*=a[j]==a[b[0]]
    for j in range(d):r-=r.mean(axis=j,keepdims=True)
    return r.ravel()
def matrices():
    for d in range(2,7):
        for n in sorted(set([max(d-1,2),d])):
            P,A=basis(n,d)
            if not P:continue
            x=np.stack([tensor(p,n)for p in P])
            u=np.array([[gram(p,q,n)/n**d for p in P]for q in P])
            err=abs(x@x.T-u).max()
            assert err<1.e-8
            v=np.array(A,float)*n**d
            z=abs(v@u-np.eye(len(P))).max()
            assert z<1.e-9
            yield dict(d=d,n=n,size=len(P),error=err,inverse=z,conditioning=np.linalg.cond(u))
def arbitrary():
    rng=np.random.default_rng(3609)
    for d,n in [(3,4),(4,3),(5,4),(5,5),(6,5),(6,7)]:
        M=rng.normal(size=(n,4));N=center(M)
        for i,p in enumerate(partitions(d)):
            row=rng.integers(0,4,d)
            v=np.prod([np.prod(N[:,row[list(b)]],axis=1).sum()for b in p])
            g=labeled(M,M,p,row)
            assert abs(g-v)<1.e-8
            yield dict(d=d,n=n,index=i,err=abs(g-v))
def run():
    out=ROOT/'results/S369';out.mkdir(exist_ok=True)
    a=pd.DataFrame(matrices());a.to_csv(out/'checks.csv',index=False)
    print(a.round(9).to_string(index=False),flush=True)
    z=pd.DataFrame(enumerations());z.to_csv(out/'integer.csv',index=False)
    print(len(z),z[z.n==6].pairs.max(),z.permutations.max(),flush=True)
    h=pd.DataFrame(arbitrary());h.to_csv(out/'arbitrary.csv',index=False)
    print(len(h),h.err.max())
if __name__=='__main__':run()
