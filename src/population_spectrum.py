"""S310. Exact item and replicate budgets for population covariance.

Observe R vector readings of each of n iid latent vectors Z_i in R^p.
Given the latent vectors, errors have zero mean and are independent
between cells. A view may have its own unknown common offset. The
underlying law is unknown, with arbitrary mean. Compact support of
latent laws and errors suffices for the results below. No independent
knowledge of the population or of latent means is given. These are
statements about unbiased estimation, not about consistency, power,
confidence, rank recovery or a small variance.

THEOREM. Let f be any real symmetric function of the p nonnegative
eigenvalues of Cov(Z_i). A universally unbiased estimator exists for
R>=2 precisely when f is polynomial with every monomial exponent
tuple lambda satisfying

      sum(lambda) + max(lambda) <= n.                  (1)

For R=1 only constants qualify. With n>=1, increasing R beyond two
has no effect on existence. This does not preclude variance gains.

Lower bound, arbitrary estimators. Work even with noiseless copies.
Distribute mass z_i/(2L) at each of +/-sqrt(L) e_i and the rest at
zero, for nonnegative z with sum <=L. The covariance is diag(z).
An n-observation expectation is polynomial of total degree at most n
in z. Nested simplices yield a single polynomial on the whole cone.
Each homogeneous component f_k is estimable on its own here, by
interpolating at n+1 scales of all vectors. For a nonzero component,
let m be its maximal exponent in coordinate one. Use a mixture with
probability 1-t of the zero vector, probability t of a fixed law with
mean (1,0,...,0) and covariance diag(0,b_2,...,b_p), all b positive.
Its covariance has eigenvalues t(1-t), t b_2, ..., t b_p. The coefficient
of t^(k+m) is (-1)^m times the polynomial in b formed by terms having
first exponent m. It is nonzero for some choice of b, whereas every
expectation is a polynomial in t of degree at most n. Apply symmetry.
Unknown mean is crucial here. With R=1 the same iid data can consist
entirely of latent means or of noise around one common vector. These
models can realize every covariance versus zero, proving necessity.

Upper bound. Let e_j denote the elementary symmetric coefficient. Use
j+1 distinct latent draws, form j differences to the first draw in
each of views X and Y, rows of U,V. Then

      det(U V') / (j+1)!                                  (2)

is unbiased for e_j. Conditional on means, expand into matching minors.
Each minor is multilinear in the j+1 original rows, by augmenting with
a column of ones. Thus each separate-view expectation is the same
minor of the clean means. Independence between views gives a sum of
squared determinants. In an augmented (j+1)-square iid matrix with
rows w=(1,Z_S), |S|=j, the expected squared determinant is (j+1)!
times det E[w'w], by determinant expansion and independent rows.
This determinant is det Cov(Z_S). Sum the principal minors. No
within-view coordinate independence is needed. This is a cross-view
version of the established random-simplex volume identity.

For a decreasing partition lambda of k satisfying (1), its column
lengths h_a=#{j:lambda_j>=a} give an estimable basis element
prod_a e_{h_a}. Multiply (2) on disjoint groups. The cost is exactly
sum(h_a+1)=k+lambda_1. The leading monomial has exponents lambda and
coefficient one. By triangularity these products span just the stated
symmetric polynomials. Average over assignments of independent draws
as desired. The n-draw average of (2) equals e_j(X'P Y/n) times
n^j/((n-1)...(n-j)), for P subtracting the mean. To see this, sum
over row subsets first by Cauchy-Binet on [1 X_S]'[1 Y_S] and use
its Schur complement. For j=1 this is the usual sample cross-covariance
trace. No data-driven rank truncation or estimated denoising is used.

Uniqueness of the clean lift. For all n, homogeneous degree 2k,
row-symmetric, translation-invariant and orthogonally invariant clean
polynomials with degree <=2 per vector row map bijectively by iid
expectation to the homogeneous space in (1). Expand in centered iid
rows. Only monomials with every active row of degree two survive in
expectation. These give a symmetric k-linear form on symmetric
matrices evaluated on k identical covariance arguments. If the result
vanishes on the positive cone, polarization makes that entire form
zero. Its coefficients determine every all-double monomial, by row
permutation symmetry and independence of quadratic monomials. If n<k
there are no such monomials. For any remaining monomial with s active
rows, erase a singleton factor x_ij. The coefficient of the resulting
monomial in sum_i partial_{ij} f = 0 relates n-s+1 copies of the
original coefficient to coefficients on s-1 active rows, since no row
can become cubic. Induct upwards from s=k. This proves injectivity.
The symmetrized simplex products above have the required invariances,
giving surjectivity. Consequently dimension is the number of partitions
of k with length <=p and largest part <=n-k. This argument also shows
that, on the same noiseless finite panel, the averaged difference-cycle
rule and averaged product rule for any admissible moment must agree.

Alternative view of uniqueness. Even without the per-row restriction,
a symmetric statistic of n clean observations whose expectation is
zero under every iid finite-support law vanishes pointwise: use a
multinomial polynomial in the support masses, homogeneous degree n,
and extract its coefficients. Uniqueness concerns symmetric NOISELESS
statistics. Applied instead to iid PAIRS with possibly nonsymmetric
cross-covariance, uniqueness also explains why the two particular
lifts grouped and cycles agree exactly after averaging even for
arbitrary X != Y. The Cauchy-Binet argument gives paired principal
cross-minors and the trace cycles give trace powers of this same
matrix. Other off-diagonal extensions to two noisy views, such as
powers of the symmetric part of that cross-covariance, need not agree.

By the fixed-panel boundary in spectral_boundary.py the sole nonzero
line in this space also depending only on the centered finite spectrum
at degree k in eigenvalues is generated by e_k when n>k and p>=k.
Otherwise the intersection is zero at positive degree. In particular
power k needs 2k stimuli at population level, two views, whereas the
power of the finite centered spectrum needs 2k views. In neither case
is a power ratio automatically unbiased. Classical U-statistics,
symmetric functions, simplex volume, spectral-moment and cumulant
methods precede this analysis. See in particular Pronzato et al.,
Extended generalised variances (10.3150/16-BEJ821), and An exterior
algebra approach to generalised variances and cross-covariances
(10.1007/s00500-025-10600-4), identified in the targeted search.
No priority claim about the volume identity or cross-covariance.
"""
from functools import lru_cache
from math import factorial,prod
from collections import Counter
from itertools import combinations,permutations
import numpy as np

@lru_cache(None)
def parts(k,cap=None):
    """Decreasing integer partitions."""
    if k<0:return ()
    if not k:return ((),)
    if cap is None:cap=k
    return tuple((j,)+q for j in range(min(k,cap),0,-1)for q in parts(k-j,j))
def dual(lam):
    return tuple(sum(x>=j for x in lam)for j in range(1,max(lam,default=0)+1))
def cost(lam):
    return sum(lam)+max(lam,default=0)
def basis(k,p,n):
    return tuple(l for l in parts(k)if len(l)<=p and cost(l)<=n)
def elementary(c,j):
    if j==0:return np.ones(c.shape[:-2])
    if j>c.shape[-1]:return np.zeros(c.shape[:-2])
    if c.shape[-2]!=c.shape[-1]:raise ValueError('matrix')
    hk=[np.ones(c.shape[:-2])]
    tr=[];d=c
    for r in range(1,j+1):
        tr.append(d.trace(axis1=-2,axis2=-1))
        hk.append(sum((-1)**(a-1)*hk[r-a]*tr[a-1]for a in range(1,r+1))/r)
        if r<j:d=d@c
    return hk[-1]
def simplex(x,y):
    """Minimal number of draws j+1. Last axes draws, features."""
    if x.shape!=y.shape:raise ValueError('shape')
    n,p=x.shape[-2:]
    if n<2:raise ValueError('at least two stimuli')
    if n>p+1:return np.zeros(x.shape[:-2])
    a=x[...,1:,:]-x[...,:1,:];b=y[...,1:,:]-y[...,:1,:]
    return np.linalg.det(a@b.swapaxes(-1,-2))/factorial(n)
def all_simplex(x,y,j):
    n,p=x.shape[-2:]
    if j>=n:raise ValueError('too few draws')
    if x.shape!=y.shape:raise ValueError('shape')
    a=x-x.mean(-2,keepdims=True);b=y-y.mean(-2,keepdims=True)
    c=a.swapaxes(-1,-2)@b if n>=p else a@b.swapaxes(-1,-2)
    return elementary(c,j)/prod(range(n-j,n)) if j<=p else np.zeros(x.shape[:-2])
def grouped(x,y,h):
    """One ordered assignment to disjoint minimal groups of sizes h_i+1."""
    n=x.shape[-2]
    if sum(h)+len(h)>n:raise ValueError('budget')
    i=0;v=1
    for j in h:
        v=v*simplex(x[...,i:i+j+1,:],y[...,i:i+j+1,:])
        i+=j+1
    return v
def power_terms(k):
    """Newton expansion as products of elementary coefficients."""
    for h in parts(k):
        d=prod(factorial(v)for v in Counter(h).values())
        coeff,r=divmod(k*factorial(len(h)-1),d)
        assert not r
        yield ((-1)**(k-len(h))*coeff,h)
def group_power(x,y,k):
    if k<1:raise ValueError('order')
    return sum(c*grouped(x,y,h)for c,h in power_terms(k) if max(h)<=x.shape[-1])
def cycles(x,y,orders):
    """One assignment of 2 sum(orders) distinct stimuli to trace cycles."""
    k=sum(orders)
    if not orders or min(orders)<1:raise ValueError('orders')
    if x.shape!=y.shape or x.shape[-2]<2*k:raise ValueError('budget')
    a=x[...,:2*k:2,:]-x[...,1:2*k:2,:]
    b=y[...,:2*k:2,:]-y[...,1:2*k:2,:]
    idx=[];i=0
    for j in orders:
        idx.extend(list(range(i+1,i+j))+[i]);i+=j
    return np.prod(np.sum(a*b[...,idx,:],axis=-1)*.5,axis=-1)

