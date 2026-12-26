"""S307. Relate a random-stimulus power estimator to fixed-condition targets.

The paired-difference eigenmoment of Pospisil & Pillow (2025, PNAS,
doi:10.1073/pnas.2506535122, corrected code access 2533074122,
signal_er_eig_momk_centered in dapospisil/revisit_hid_geom, blob
02ed845b33e90020e191a3faa5b061d4708642f0) explicitly assumes iid
stimulus selection. We use the second order and multiply by the
feature count, i.e. total squared spectral energy instead of its
coordinate average. Below is an independent implementation and a
closed form for its exact average over stimulus pairings.

Center X,Y in trials. For n>=4 let G=X Y', C=G/n, A=tr(C)^2,
B=tr(C^2), U=||C||_F^2, D=n sum diag(C)^2. On any four distinct rows, form paired
contrasts 12 and 34 scaled by 1/sqrt(2). The product of the cross
inner products (X12.Y34)(X34.Y12) averaged over these four indices
equals
 L = n/(n-3) B - n/((n-2)(n-3)) D + n/((n-1)(n-2)(n-3)) (A+U-B).
Indeed writing s=sum G_ii^2, q=tr(G^2), p=tr(G), expansion gives
 E G_12 G_21 - 2 E G_12 G_23 + E G_12 G_34. The numerator sums are
 q-s, 2s-q, p^2+q+||G||_F^2-6s respectively with falling factorial denominators.
Use row and column sums zero. This counts *every ordered distinct*
quadruple, also for odd n. The closed form is quadratic in observations
per panel and invariant to an arbitrary added vector in each view.

In expectation L estimates the same expression on the fixed panel
means since each term of the quadruple uses distinct cells. For iid
stimuli it estimates tr(Sigma^2): the two centered contrasts use
independent stimulus pairs and both have covariance Sigma. For a
fixed panel it need not estimate B of the means, even noiselessly.
The other estimable combination e2=(A-B)/2 is exactly the fixed
second elementary coefficient. For iid stimuli it has expectation
 (n-1)(n-2)/n^2 e2(Sigma), by the squared simplex identity or counting
independent rows in Cauchy-Binet. Hence for iid sampling one can
also estimate tr(Sigma)^2 by L + 2 n^2/((n-1)(n-2)) e2. None of
these facts implies unbiasedness for a ratio.

For centered fixed panels with n>=4 and >=2 features, all homogeneous
quartic polynomials invariant under orthogonal feature maps and trial
permutations lie in span(A,B,D) on clean means. Orthogonal invariance
pairs feature indices into inner products. Expanding orbit sums by
coincidence partitions of the four trial indices leaves no singletons
after centering, only the three pair partitions and the one all-equal
partition. Thus at most two Gram pair contractions and a diagonal one.
These are independent by evaluating distinct exemplars. With <=3
runs a single variable trial cannot enter quartically. At least one
dimension is eliminated (e.g. A fails). L and e2 are independent
estimable invariants at two runs, so they span exactly the allowed
subspace (and no nonzero quartic is estimable at one run). Independent
here is linear independence of the polynomials, not of their samples.
"""
from itertools import permutations
import numpy as np

def center(x):
    a=np.asarray(x,float)
    return a-a.mean(-2,keepdims=True)

def gram_values(g):
    """Last dimensions are n by n trial Gram, not divided by n."""
    n=g.shape[-1]
    if n<4 or g.shape[-2]!=n:raise ValueError('need four rows')
    diag=g.diagonal(axis1=-2,axis2=-1)
    V=diag.sum(-1)/n
    A=V*V
    B=(g*g.swapaxes(-1,-2)).sum((-2,-1))/(n*n)
    D=(diag*diag).sum(-1)/n
    E=(A-B)*.5
    U=(g*g).sum((-2,-1))/(n*n)
    L=bridge(A,B,D,n,U)
    return np.stack([V,A,B,D,E,L],-1)

def bridge(A,B,D,n,U):
    if n<4:raise ValueError('need four rows')
    return n/(n-3)*(B-D/(n-2)+(A+U-B)/((n-1)*(n-2)))

def values(x,y):
    """Choose smaller contraction matrix."""
    x=center(x);y=center(y)
    n,k=x.shape[-2:]
    if n<=k:return gram_values(x@y.swapaxes(-1,-2))
    c=(x.swapaxes(-1,-2)@y)/n
    V=c.trace(axis1=-1,axis2=-2)
    A=V*V;B=(c*c.swapaxes(-1,-2)).sum((-2,-1))
    D=((x*y).sum(-1)**2).mean(-1)
    E=(A-B)*.5
    xx=x.swapaxes(-1,-2)@x
    yy=y.swapaxes(-1,-2)@y
    U=(xx*yy).sum((-2,-1))/(n*n)
    return np.stack([V,A,B,D,E,bridge(A,B,D,n,U)],-1)
def direct(g):
    n=len(g)
    return np.mean([(g[i,k]-g[i,l]-g[j,k]+g[j,l])*(g[k,i]-g[k,j]-g[l,i]+g[l,j])
        for i,j,k,l in permutations(range(n),4)])/4
def paired(g):
    """One stimulus pairing as in the referenced second-moment estimator."""
    n=g.shape[-1]//2*2
    v=g[...,:n,:n]
    h=.5*(v[...,::2,::2]+v[...,1::2,1::2]-v[...,1::2,::2]-v[...,::2,1::2])
    a,b=np.triu_indices(n//2,1)
    return (h[...,a,b]*h[...,b,a]).mean(-1)
