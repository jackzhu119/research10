"""S311b. A distribution-free choice at equal null covariance.

Consider all homogeneous quartics symmetric in n paired rows X_i,Y_i,
invariant to arbitrary separate shifts of the two views, invariant to
joint orthogonal feature transformations, multiaffine per vector cell.
At clean X=Y the required polynomial is a L_A + b L_B. Here C denotes
population cross-covariance and L_A,L_B,L_U are the complete paired
estimators for A=tr(C)^2, B=tr(C^2), U=tr(CC'). Assume n>=4, p>=2.

An expectation over arbitrary iid *pairs*, not assumed exchangeable,
is injective by the multinomial argument in population_spectrum.py.
Shifts let us center each margin. Surviving monomials must use both
cells in each of two rows. Hence the expectation is an orthogonally
invariant quadratic in C, a linear combination of A,B,U by invariant
pairing of four indices. They are independent for general C (one can
use C=I, a diagonal projector and an off-diagonal matrix unit; every
real C is realizable). On symmetric C the sole ambiguity is U-B.
Every possible extension therefore has the form

       T_c = a L_A + (b-c) L_B + c L_U.

At the null let all vector cells be independent, centered after view
shifts, with the same covariance V, not necessarily identically
distributed, Gaussian, isotropic or coordinate independent. Select
two unordered X rows i<j and two unordered Y rows k<l. For ordered
alignment (i,k;j,l) use weight
 w = (-1)^s/(n)_{4-s} for s=1_{i=k}+1_{j=l}
if {i,k} and {j,l} disjoint, zero otherwise. For (i,l;j,k) let
the weight be z. This is the direct expansion in complete_moment.py.
With T0=(Xi.Yk)(Xj.Yl), T1=(Xi.Yl)(Xj.Yk), T2=(Xi.Xj)(Yk.Yl),
the vector of estimates for this support is
  2 [w T0+z T1, w T1+z T0, (w+z)T2].
Different supports are uncorrelated. The three T's have diagonal second
moment u=(tr V^2)^2, common off-diagonal v=tr V^4 by independence.
Let S=sum(w+z)^2, D=sum(w-z)^2 over supports. For 2,1,0 overlapping
rows the counts are binom(n,2) times 1,2(n-2),binom(n-2,2), respectively.
Thus with d=(n-1)(n-2), D=1/(2d), S=D+1/(n)_4. The variance is

  4 ((u-v){ S[(a+b-c)^2/2+c^2] + D(a-b+c)^2/2 }
     + v S(a+b)^2).

The minimum at rank(V)>=2 occurs uniquely at

      c = [a+(d-1)b]/(2d-1).

Every coefficient ties if rank(V)<=1. A fixed clean-panel e2 has
a=-b=d/(2n^2), because the unbiased complete cross-simplex determinant
equals e2 of the centered cross Gram times n^2/d. Thus even the
fixed elementary coefficient admits an alternative unbiased statistic
with lower variance at this null. The derivation is not a claim for
arbitrary unequal covariances, finite nonzero signals or estimators
outside this class.
"""
from itertools import combinations
from math import comb
import numpy as np
from complete_moment import quartic_grams
from spectral_bridge import center,gram_values

def coeff(n,a,b):
    if n<4:raise ValueError('four conditions')
    d=(n-1)*(n-2)
    return (a+(d-1)*b)/(2*d-1)
def target(n,mode):
    w=(n-1)*(n-2)/(2*n*n)
    return dict(power=(0.,1.),area=(w,-w),square=(1.,0.))[mode]
def variance(n,a,b,c,V):
    if n<4:raise ValueError('four conditions')
    W=V@V
    u=W.trace()**2;v=np.trace(W@W)
    D=.5/((n-1)*(n-2));S=D+1/(n*(n-1)*(n-2)*(n-3))
    return 4*((u-v)*(S*((a+b-c)**2/2+c*c)+D*(a-b+c)**2/2)+v*S*(a+b)**2)
def lifts(G,H,K):
    """A,B,U on centered XY',XX',YY' trial Grams."""
    n=G.shape[-1]
    b,u,_=np.moveaxis(quartic_grams(G,H,K),-1,0)
    e=gram_values(G)[...,4]
    a=b+e*(2*n*n/((n-1)*(n-2)))
    return np.stack([a,b,u],axis=-1)
def estimate(x,y):
    x=center(x);y=center(y)
    return lifts(x@y.swapaxes(-1,-2),x@x.swapaxes(-1,-2),y@y.swapaxes(-1,-2))
def score(d,n,mode,c=None):
    a,b=target(n,mode)
    if c is None:c=coeff(n,a,b)
    return a*d[...,0]+b*d[...,1]+c*(d[...,2]-d[...,1])
def support(n):
    """Weights from the uncentered expansion. Each support has four cells."""
    def wt(i,k,j,l):
        if i==l or j==k:return 0.
        s=int(i==k)+int(j==l)
        return (-1.)**s/(np.prod(np.arange(n-3+s,n+1)))
    for i,j in combinations(range(n),2):
        for k,l in combinations(range(n),2):
            a=wt(i,k,j,l);b=wt(i,l,j,k)
            yield (i,j,n+k,n+l),2*np.array([[a,b,0],[b,a,0],[0.,0.,a+b]])
def all_orders(z,L):
    """Exact coefficient variances under nonzero signal and cell-specific noise.

    For each cell row w_i=z_i+L_i e_i, e_i standardized, errors across
    cells independent. Multi-affine terms on nonempty subsets of cells
    are orthogonal. Return the value at the means and four covariance
    matrices, one per order of the perturbation. L is 2n x p x p.
    """
    n,p=z.shape
    h=np.concatenate([np.vstack([z,z])[:,:,None],L],axis=-1).transpose(0,2,1)
    full=np.einsum('iap,jbp->ijab',h,h)
    bank={}
    for (i,j,k,l),W in support(n):
        a=full[i,k][:,None,:,None]*full[j,l][None,:,None,:]
        b=full[i,l][:,None,None,:]*full[j,k][None,:,:,None]
        c=full[i,j][:,:,None,None]*full[k,l][None,None,:,:]
        t=(W@np.stack([a,b,c]).reshape(3,-1)).reshape(3,*a.shape)
        q=(i,j,k,l)
        for d in range(5):
            for sel in combinations(range(4),d):
                u=tuple(q[v]for v in sel)
                sl=(slice(None),)+tuple(slice(1,None)if v in sel else 0 for v in range(4))
                val=t[sl].reshape(3,-1)
                if u not in bank:bank[u]=val.copy()
                else:bank[u]+=val
    parts=np.zeros((4,3,3))
    for u,v in bank.items():
        if u:parts[len(u)-1]+=v@v.T
    return bank[()].ravel(),parts

