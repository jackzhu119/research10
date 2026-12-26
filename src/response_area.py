"""S305. Direction, rank, and an area that needs only two measurements.

Let Z be the double-centered T x K mean panel, K>=3. H=Z'Z/T,
e_j(H) the elementary symmetric coefficients of its eigenvalues. For
positive trial amplitudes a_i, one latent selected item per trial and
sign theta=+/-1, write the uncentered response row as theta a_i e_{c_i}.
Let s be the number of distinct selected items, b an indicator of
any within-item gain variation. Then
                         rank(Z)=min(K-1, s-1+b).
Indeed a proper subset of the centered item vectors is independent.
One positive point per ray then has affine dimension s-1. Two distinct
points on one ray put the origin in the affine hull and hence give
dimension s. With all rays represented, their positive multiples have
affine hull equal to the entire centered space: if a centered vector
has constant inner product with all of them, all its coordinates are
weakly of the same sign and hence zero. Therefore the exact sign
criterion in S296 is equivalent to rank>=2, or e_2(H)>0.

Let A_ijk be squared parallelogram area from the two differences in
a triple after within-row centering. The identity
     e_2(H)=sum_{i<j<k} A_ijk / T^3
follows by applying Cauchy-Binet to [1,Z[:,a],Z[:,b]] for each pair
of items. The corresponding coefficient of |F| is P/K from S296.
On one ray A=P=0. If just two selected items, with first two rows
on the same ray and gains a,b,c,
 A=(K-2)/K (a-b)^2 c^2,     P/K=A(a+b+c).
If three different items,
 A=(K-2)/K (a^2 b^2+a^2 c^2+b^2 c^2) + 2abc(a+b+c)/K,
 P/K=A(a+b+c)-abc(ab+bc+ca).
These follow using q_i.q_j=1[i=j]-1/K for centered unit indicators.
Therefore
      2 min(a) e_2 <= |F| <= 3 max(a) e_2.
For the lower bound on a distinct triple use both
 a^3 b^2+b^3 a^2 >= 2 min(a,b,c) a^2 b^2
and sum of squares plus pair products >= 2 min(a,b,c) (a+b+c).
The lower constant is attained at equal amplitudes. The upper is
approached on two rays by making a,b distinct but arbitrarily close
to c=max(a,b,c). In particular F=2 theta a e_2 at constant gain.
The ratio is ill-conditioned at small areas and is not used here
for classifying individual data.

General signal model. Let two independent panels X,Y have mean M up
to separate additive offsets, and within each panel independent row
vectors with arbitrary coordinate dependence. After deterministic
left/right projections (including centering), every minor of X has
mean the same minor of M: by Cauchy-Binet reduce to unprojected minors,
multilinear in distinct rows. Thus e_j(X'Y/T) is unbiased for e_j(H)
for *every* j, by multiplying corresponding minors across panels.
It suffices that the expected unprojected minors have this property,
e.g. independent columns instead of rows. Within-row translations
are removed by right centering and per-panel column translations by
left centering, exactly. Gain changes between panels do not generally
give the desired coefficients. No analytic rank selection follows
from a single noisy realization. Two repetitions are generically
sharp: fix j-1 independent contrasts and vary a final row along a
transverse line. The squared projected volume is quadratic in its
mean, so one arbitrary draw cannot suffice by a Bernoulli mixture.
"""
from itertools import combinations
import numpy as np
from gain_orientation import residual

def area(z,w=None):
    """Second elementary coefficient of z' w / T (last two dimensions)."""
    if w is None:w=z
    if z.shape!=w.shape:raise ValueError('matching panels')
    t,k=z.shape[-2:]
    a=z.swapaxes(-1,-2)@w if k<=t else z@w.swapaxes(-1,-2)
    return .5*(a.trace(axis1=-2,axis2=-1)**2-(a*a.swapaxes(-1,-2)).sum((-2,-1)))/(t*t)

def exterior(z,w=None,d=3):
    """e_0,...,e_d by Newton sums. No eigenvalue clipping."""
    z=np.asarray(z,float);w=z if w is None else np.asarray(w,float)
    if z.shape!=w.shape or d<0:raise ValueError('shape')
    t,k=z.shape[-2:]
    a=(z.swapaxes(-1,-2)@w if k<=t else z@w.swapaxes(-1,-2))/t
    h=a
    values=[np.ones(z.shape[:-2])];tr=[None]
    for j in range(1,d+1):
        tr.append(h.trace(axis1=-1,axis2=-2))
        values.append(sum((-1)**(i+1)*tr[i]*values[j-i]for i in range(1,j+1))/j)
        if j<d:h=h@a
    return np.stack(values,-1)

def label_area(y,g,k):
    a,b,c=g
    if len(set(y))==1:return 0.
    if len(set(y))==3:return ((k-2)*(a*a*b*b+a*a*c*c+b*b*c*c)+2*a*b*c*(a+b+c))/k
    if y[0]==y[2]:b,c=c,b
    if y[1]==y[2]:a,c=c,a
    return (k-2)*(a-b)**2*c*c/k

def rank_prediction(labels,gains,k):
    pool={}
    for i,x in zip(labels,gains,strict=True):
        if x<=0 or i<0 or i>=k:raise ValueError('unknown sign, missing or invalid')
        pool.setdefault(int(i),set()).add(float(x))
    return min(k-1,len(pool)-1+int(any(len(w)>1 for w in pool.values())))
