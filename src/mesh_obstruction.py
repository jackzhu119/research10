"""S365. Exact certificate against any remaining-inventory policy.

On the 6:3 case the full tree program gives both upper and lower
witnesses. Round and renormalize as fractions, and check without using
the solver's numerical error estimate. The three root/depth-two groups
below all have full structural support. A realized prefix with missing
probability on some actions is not excluded in the argument.

For any unnormalized local masses p_i of total w>0, any z_i>0 of mean
1 and slack D=sum p_i z_i^2-H(p), put t_i=p_i z_i. Optimize along
z+s(e_i-e_j), retaining the mean constraint (nonnegativity not needed).
This gives D>=(t_i-t_j)^2/(p_i+p_j) whenever the denominator is positive.
Hence max t-min t <= sqrt(w D). Let S=sum 1/z_i, r_i=(1/z_i)/S. For
any event A, write t_A for the weighted mean under r within A. Then
 p(A)/w-r(A) = r(A)(1-r(A)) S (t_A-t_notA)/w.
Its absolute value is <=S/4 sqrt(D/w).

In a design of value >=L the local D at EVERY prefix is <=U-L by the
additive dual bound U. First use w=1 to bound below the masses of
histories 01 and 10. Then bound the probability of letter 1 immediately
after either, using their respective supporting z's at depth two.
The intervals are disjoint, while remaining inventory is identical.
This excludes the entire inventory-only class with a positive objective
margin, including alternative optima and policies putting zero on some
paths. A hidden random seed whose posterior depends on the prefix is
not an inventory-only law in observable conditional probabilities.
"""
from fractions import Fraction as F
from math import isqrt
import numpy as np
import pandas as pd
from assignment_cones import program,masses
from pair_baselines import path_set
from measure_source import ROOT

def upper_sqrt(x,D=10**12):
    if x<0:raise ValueError('negative')
    h=isqrt(x.numerator*D*D//x.denominator)
    a=F(h+1,D)
    assert a*a>=x
    return a
def integral(y):
    return tuple(max(1,int(round(x*10**12)))for x in y)
def rational_bounds():
    a=path_set(9,3);m=len(a);M=masses(a,2,2)
    s={}
    _,x=program([[1]*m],np.ones(1),M,np.ones(4)/4,np.ones(m)/m,witness=s)
    # Each path contributes integer mass. A grouped sparse map contains
    # only 0/1; form every sum with integer arithmetic.
    y=integral(x);tot=sum(y)
    assert min(y)>0
    P=M.tocsr();assert (P.data==1).all()
    z=[];path=[F(0)]*m;lower=F(0)
    for j,row in enumerate(s['z']):
        v=integral(row);f=tuple(F(4*r,sum(v))for r in v)
        assert sum(f)==4
        mass=[]
        for i,c in enumerate(f):
            r=j*4+i
            idx=P.indices[P.indptr[r]:P.indptr[r+1]]
            mass.append(F(sum(y[int(l)]for l in idx),tot))
            for l in idx:path[int(l)]+=c*c
        lower+=16/sum(1/g for g in mass)
        z.append(f)
    U=max(path);assert lower<=U and U-lower<F(1,10**7)
    # Structural check of every row needed by the interval proof.
    def witness(prefix):
        sel=np.flatnonzero((a[:,:len(prefix)]==np.array(prefix,dtype=int)).all(1))
        for j,f in enumerate(z):
            if set(P[4*j:4*j+4].indices)==set(sel):
                for i in range(4):
                    y=P[4*j+i].indices
                    assert np.all(2*a[y,len(prefix)]+a[y,len(prefix)+1]==i)
                return f
        raise ArithmeticError('absent prefix')
    return lower,U,witness
def verify():
    lower,U,at=rational_bounds();price=F(1,100000)
    e=U-(lower-price)
    def interval(prefix,which,w):
        f=at(prefix)
        S=sum(1/u for u in f);b=sum(1/f[j]for j in which)/S
        radius=S*upper_sqrt(e/w)/4
        return b-radius,b+radius
    lo=[];hi=[]
    for j,p in [(1,(0,1)),(2,(1,0))]:
        w,_=interval((),[j],F(1))
        assert w>0
        l,u=interval(p,[2,3],w)
        lo.append(l);hi.append(u)
        yield dict(prefix='p'+''.join(map(str,p)),minimum_mass=float(w),lower_next=float(l),
            upper_next=float(u),full_lower=float(lower),full_upper=float(U),
            gap_lower=float(price),inventory_upper=float(lower-price))
    assert lo[0]>hi[1]
def run():
    out=ROOT/'results/S365';out.mkdir(exist_ok=True)
    t=pd.DataFrame(verify());t.to_csv(out/'obstruction.csv',index=False)
    print(t.to_string(index=False))
if __name__=='__main__':run()
