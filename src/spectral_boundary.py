"""S306. The exact replication requirement for fixed-panel spectral functions.

Observations Y_r of shape T by p have means M plus arbitrary per-run
common row offsets. In every cell (trial i, run r) an independent
zero-mean vector error may have any compactly supported distribution,
not necessarily identical, symmetric or coordinate-independent. Let
H=Z'Z/T for Z=P M V, with P,V fixed orthogonal projections and P1=0.
Only the q=min(rank P,rank V) potentially nonzero eigenvalues matter.
A spectral function means a real symmetric function of q nonnegative
arguments. Unbiasedness is required for every M and allowed noise law.

Theorem. For q>=1 and R>=1 runs the spectral function can be estimated
unbiasedly exactly if it is a symmetric polynomial of degree at most
floor(R/2) in each individual eigenvalue, *not* total degree. No
polynomial restriction is imposed on the estimator. There is a
sample-wise offset-invariant construction.

Necessity. Fix a row i with P e_i nonzero. Use the normalized vector
P e_i / ||P e_i|| as the first left singular vector, and choose other
orthonormal left and right vectors in the two projected spaces. Prescribe
any other q-1 eigenvalues by taking a background sum of corresponding
outer products with the required scaling. Vary only unprojected row i by
adding x sqrt(T)/||P e_i|| times the first right vector. Thus only the
first squared singular value divided by T varies and equals x^2. Freeze
all other observations, set offsets to zero, and sample that row iid
at two endpoints with the mixing probability giving mean x. Expected
statistics are polynomials in x of degree <=R on each bounded interval.
Overlaps make these the same polynomial globally, and the target is
even. Thus its degree in x^2 is <=floor(R/2), holding everything else
fixed. Use symmetry, then interpolation on a product grid of m+1
distinct nonnegative nodes per coordinate, m=floor(R/2), to obtain
a single multivariate polynomial with those degree bounds.

Sufficiency. Elementary symmetric polynomials e_j are estimable from
two runs with independent rows by Cauchy-Binet, as in response_area.py.
For each decreasing exponent tuple lambda of length q with lambda_1<=m,
put h_j=#{i: lambda_i>=j}, 1<=j<=lambda_1. The lexicographic leading
term of product_j e_{h_j} is the monomial of exponents lambda with
coefficient one. No variable has exponent >m. The products are a
triangular basis of the symmetric polynomials in this box, by counting
decreasing exponent tuples. Multiply elementary estimates on disjoint
run pairs to estimate each product. This also gives existence for
unbounded errors with finite first absolute moments: each factor of an
expanded minor involves distinct cells and all panels are independent.

Corollaries for fixed stimuli. Every nonconstant elementary coefficient
requires exactly two runs. Power sums or powers of trace of order k need
exactly 2k runs. No finite number suffices for exact universal unbiased
rank, log-determinant at a positive ridge, or individual ordered
eigenvalues and participation ratio for q>=2 (even on the positive
orthant). The corresponding individual eigenvalue for q=1 is trace.
These conclusions do not cover iid sampling of stimuli to estimate
population moments instead of the spectrum of the fixed mean panel.

Second order. C_12=Z_1' Z_2 / T. Since e_2(C_12) is unbiased,
 E tr(C_12^2) - tr(H^2)
 = E (tr C_12)^2 - (tr H)^2 = Var(tr C_12).
The two biases cancel identically. This involves the matrix square,
not the Frobenius square. In particular a fourth-order contribution
survives in each power statistic no matter how well repeated labels
agree. Four independent runs identify both raw targets. With two,
absence of bias for one difference conveys no rank decision.
"""
from itertools import combinations,combinations_with_replacement
from functools import lru_cache
from math import comb
import numpy as np

def box(q,m):
    return tuple(tuple(reversed(v))for v in combinations_with_replacement(range(m+1),q))
def factors(lam):
    return tuple(sum(i>=j for i in lam)for j in range(1,max(lam)+1))
def newton(z,d):
    """Exact coefficients for symbolic or integral input eigenvalues."""
    out=[1]+[0]*d
    for s in z:
        for j in range(d,0,-1):out[j]=out[j]+s*out[j-1]
    return out
def metrics(x,y):
    """Projected and already centered panels (..., conditions, features)."""
    if x.shape!=y.shape:raise ValueError('shape')
    n,k=x.shape[-2:]
    c=x.swapaxes(-1,-2)@y if n>=k else x@y.swapaxes(-1,-2)
    c=c/n
    v=c.trace(axis1=-1,axis2=-2)
    p=(c*c.swapaxes(-1,-2)).sum((-2,-1))
    return np.stack([v,v*v,p,(v*v-p)*.5],-1)
def moments4(x):
    """Exact average over 6 pairs and all 3 pair splits of one four-run array.

    Return estimates of tr(H), biased s1^2, biased s2, unbiased e2 from
    pairs, then independent estimates of s1^2 and s2, hence also e2.
    The unused fourth-order for imperfectly paired targets is retained.
    """
    x=np.asarray(x,float)
    if x.shape[-3]!=4:raise ValueError('four panels')
    x=x-x.mean(-2,keepdims=True)
    pairs=list(combinations(range(4),2))
    m=[metrics(x[...,i,:,:],x[...,j,:,:])for i,j in pairs]
    train=np.mean(m,axis=0)
    n,k=x.shape[-2:]
    def cross(i,j):
        a=x[...,i,:,:];b=x[...,j,:,:]
        return (a.swapaxes(-1,-2)@b if n>=k else a@b.swapaxes(-1,-2))/n
    v=[];w=[]
    for ix,(l,r)in enumerate(zip(pairs[:3],pairs[::-1][:3])):
        assert len(set(l+r))==4
        v.append(m[ix][...,0]*m[5-ix][...,0])
        a=cross(*l);b=cross(*r)
        w.append((a*(b+b.swapaxes(-1,-2))).sum((-2,-1))/2)
    v=np.mean(v,axis=0);w=np.mean(w,axis=0)
    return np.concatenate([train,np.stack([v,w,(v-w)/2],-1)],-1)
NAMES=('trace','square2','power2','area2','square4','power4','area4')
