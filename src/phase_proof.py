"""S176. Independent symbolic and timestamp checks of the phase projection."""
from fractions import Fraction as F
from itertools import product
from math import gcd
from pathlib import Path
import sys
import sympy as sp
import pandas as pd
import numpy as np
from phase_balanced import weights,distortion,PhaseBalanced

def exact(p,q):
    g=gcd(p,q);b=p+q
    grid=sorted(set(F(j,n) for n in (p,q) for j in range(n+1)))
    matrix=[]
    for a in grid[:-1]:
        row=[0]*b;row[int(a*p)]=p;row[p+int(a*q)]=-q
        matrix.append(row)
    vectors=sp.Matrix(matrix).nullspace()
    assert len(vectors)==g
    # Each basis vector is an arbitrary pair of sample weights. Check exact
    # orthogonality of the projected residual to the full null space.
    z=[[F(int(w.p),int(w.q)) for w in v] for v in vectors]
    cases=positive=naive=0
    for R in range(b+1):
        T=b+3;r=F(R,b);level=F(b,2*T)
        def overlap(n,i):return min(F(1),max(F(0),n*r-(n-i-1)))
        u=[level*overlap(g,j*g//n)/n for n in (p,q) for j in range(n)]
        approx=weights(p,q,R,T)
        np.testing.assert_allclose(np.concatenate(approx),list(map(float,u)),atol=1e-14,rtol=1e-14)
        assert sum(u)==F(R,T)
        unpaired=[level*overlap(n,j)/n for n in (p,q) for j in range(n)]
        # Evaluate all cancellations at the joint grid, without LCM discretization.
        assert all(p*u[int(a*p)]==q*u[p+int(a*q)] for a in grid[:-1])
        naive+=any(p*unpaired[int(a*p)]!=q*unpaired[p+int(a*q)] for a in grid[:-1])
        density=[n for n in (p,q) for _ in range(n)]
        for v in z:
            assert sum(n*(a-c)*d for n,a,c,d in zip(density,u,unpaired,v,strict=True) if d)==0
        value=2*level**2*r-sum(n*a*a for n,a in zip(density,u,strict=True))
        rem=(R*g)%b
        assert value==F(rem*(b-rem),2*g*T*T)
        assert abs(float(value)-distortion(p,q,R,T))<1.e-14
        cases+=1;positive+=value>0
    return dict(p=p,q=q,nullity=len(z),cases=cases,nonzero_error=positive,asymmetric_naive=naive)

def anti(p,q,rng):
    # Random piecewise constant contrast on the union of the two observed grids.
    grid=sorted(set(F(j,n) for n in (p,q) for j in range(n+1)))
    a=np.array([float(k) for k in grid])
    v=np.r_[0,np.cumsum(np.diff(a)*rng.normal(size=len(a)-1))]
    return tuple(n*np.diff(np.interp(np.arange(n+1)/n,a,v)) for n in (p,q))

def literal(past,L):
    T=min(2*L,sum(len(a)+len(b) for a,b in past));remain=T
    value=np.zeros((2,2))
    for a,b in reversed(past):
        R=min(remain,len(a)+len(b))
        for x,w in zip((a,b),weights(len(a),len(b),R,T),strict=True):
            value[:,0]+=w@x;value[:,1]+=w@(x*x)
        remain-=R
        if not remain:break
    assert not remain
    return value

def continuous():
    rng=np.random.default_rng(176);out=[]
    for L in [2,47,151,226,750,937]:
        start=np.array([[0.,1.],[1.,1.]])
        z,flip,perturb=[PhaseBalanced(L,start) for _ in range(3)]
        past=[];err=anti_error=swap_error=sd_change=0.
        for k in range(180):
            p,q=rng.integers(1,230,size=2).tolist()
            if k%9==0:q=p
            a,b=[rng.normal(size=(n,2)) for n in (p,q)]
            u,v=anti(p,q,rng)
            for ref,x,y in [(z,a,b),(flip,b,a),(perturb,a+u[:,None],b-v[:,None])]:
                previous=ref.moments().copy()
                ref.consume(x);np.testing.assert_array_equal(previous,ref.moments())
                ref.consume(y)
            past.append((a,b))
            err=max(err,np.max(abs(z.moments()-literal(past,L))))
            swap_error=max(swap_error,np.max(abs(z.moments()-flip.moments())))
            anti_error=max(anti_error,np.max(abs(z.moments()[:,0]-perturb.moments()[:,0])))
            sd_change=max(sd_change,np.max(abs(z.affine()[:,1]-perturb.affine()[:,1])))
        assert max(err,swap_error,anti_error)<1e-10 and sd_change>0
        out.append(dict(capacity=L,observations=len(past),timestamp=err,swap=swap_error,location=anti_error,scale_change=sd_change))
    return out

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    z=pd.DataFrame([exact(p,q) for p,q in product(range(1,17),repeat=2)])
    z.to_csv(dest/'symbolic.csv',index=False)
    w=pd.DataFrame(continuous());w.to_csv(dest/'stream.csv',index=False)
    print(z.sum().to_dict());print(w.to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
