"""S302. Unbiased unequal-amplitude witness under trial independence.

The S296 degree-five F is zero on rank-one matrices after double
centering. A perturbation D confined to one row has rank <=1. By
invariance to row permutations fixing that row, the other rows of
the gradient at D coincide. The exceptional row vanishes by varying
D in that same row. The gradient sums to zero by invariance to item
offsets, so it vanishes altogether. Similarly for a single column.
Thus the coefficients of degree five and four in *each row* or
*each item* vanish, leaving at most degree three. A panel with just
two nonzeros a,c in distinct rows and distinct columns has
  F = (T-2)(K-2)/(K T^3) a^2 c^2 (a+c)
by the S296 triple expansion. Hence three repetitions in each row are
sharp for this estimand under arbitrary independent training noise
(Bernoulli mixtures in one cell). Two are sharp if symmetric.
This is not a lower bound for every possible sign estimator.

Assume independent rows and within-row independent repeated observations
with common means, arbitrary joint coordinates inside an observation.
Use distinct factors within each row for an unbiased product of degree
<=3. For two symmetric observations a cubic term with arguments X,Y is
2 B((X+Y)/2) - (B(X)+B(Y))/2 for a cubic B, by S298. The expectation of
a quadratic is calculated from cross products, and first moments by
simple averaging. These arguments also allow independent rows whose
joint errors admit separate sign flips within row for symmetric rules.

For iid repetition within each independent row, the distinct rule for
three or more repeats is unique among statistics symmetric separately
in each row's observations which are unbiased for all finite-support
laws. Expand the expectation in the arbitrary row-specific probability
masses, homogenize row by row, and equate coefficients. Symmetrizing
any other universally unbiased rule within rows cannot increase
variance. For n>=5 this is the exact average of the S296 cross-five
estimator over independent within-row permutations. The variance
comparison extends to any jointly row-wise permutation-invariant law
with finite second moments of the statistics. Such a law need *not*
give unbiased estimates of the target.

Fast implementation. In each triple the S296 sum G is formed from
terms with two repeated occurrences of item j and three of item l.
Use the precomputed integer coefficients of expansions with three
row labels. For each row the needed powers x_j^a x_l^b have a+b<=3,
with >=2 active row labels in any term. Collapse the sum over distinct
trial assignments by inclusion-exclusion. The required computation is
O(R T K + T K^2) for moments at fixed R using the explicit sums below
(the R-dependent cross-moment work is O(R T K^2) at variable R).
No trial triples, fifth tensors or replicate permutations are stored.
"""
from itertools import product
from functools import lru_cache
from collections import Counter
import numpy as np

@lru_cache(None)
def terms():
    M=3*np.eye(3,dtype=int)-1
    factors=Counter()
    for z in product(range(3),repeat=5):
        a=M[:,z]
        h=5*a[:,:2].prod(1).sum()*a[:,2:].prod(1).sum()-6*a.prod(1).sum()
        v=tuple(sorted(((z[:2].count(i),z[2:].count(i))for i in set(z)),reverse=True))
        factors[v]+=int(h)
    out={k:v for k,v in factors.items()if v}
    assert all(len(k)in(2,3)and all(sum(j)<=3 for j in k)for k in out)
    return out

def repeat_tables(x,law):
    # x is (...,R,T,K), centered *within each trial only*. Removing
    # item means at this stage would couple different trial errors.
    n=x.shape[-3]
    if n<2 or law in ('independent','harmonic')and n<3:raise ValueError('views')
    if law not in ('independent','pair','harmonic','raw'):raise ValueError('law')
    if law=='pair'and n!=2:raise ValueError('pair')
    x=x-x.mean(-1,keepdims=True)
    u=x.sum(-3);v=(x*x).sum(-3);c=(x*x*x).sum(-3)
    X=x.swapaxes(-3,-2)
    D=X.swapaxes(-2,-1)@X
    E=(X*X).swapaxes(-2,-1)@X
    p=u/n
    h=u[...,None];l=u[...,None,:]
    a=v[...,None];b=v[...,None,:]
    if law=='raw':
        q=p*p;P=p[...,None]*p[...,None,:]
    else:
        q=(u*u-v)/(n*(n-1));P=(h*l-D)/(n*(n-1))
    # Entry r_3, r_21 or r_111 of the symmetric weight tensor.
    if law in ('pair','harmonic'):
        r21=2/(n**3*(n-1));r3=-(n-1)*r21
        r111=(1/(n*(n-1))-2*r21)/(n-2)if n>2 else 0.
    elif law=='raw':r3=r21=r111=1/(n**3)
    else:r3=r21=0.;r111=1/(n*(n-1)*(n-2))
    u3=r111*(u**3-3*u*v+2*c)+3*r21*(u*v-c)+r3*c
    u21=r111*(h*h*l-a*l-2*h*D+2*E)+r21*(a*l+2*h*D-3*E)+r3*E
    return {(1,0):p[...,None],(0,1):p[...,None,:],
            (2,0):q[...,None],(0,2):q[...,None,:],(1,1):P,
            (0,3):u3[...,None,:],(2,1):u21,(1,2):u21.swapaxes(-1,-2)}

def joint(h,t):
    # Keep singleton item axes for broadcasting, including when combining
    # tables that are constant along j or l.
    f,g=h[0],h[1]
    F=f.sum(-3);G=g.sum(-3);FG=(f*g).sum(-3)
    if len(h)==2:return (t-2)*(F*G-FG)
    v=h[2];V=v.sum(-3)
    return F*G*V-FG*V-(f*v).sum(-3)*G-(g*v).sum(-3)*F+2*(f*g*v).sum(-3)

def trial_fifth(x,law='independent'):
    x=np.asarray(x,float)
    t,k=x.shape[-2:]
    if t<3 or k<3:raise ValueError('shape')
    m=repeat_tables(x,law)
    g=sum(a*joint([m[i]for i in u],t)for u,a in terms().items())
    if g.shape[-2:]!=(k,k):raise AssertionError('broadcast')
    return g.sum((-2,-1))/(972*t**3)

def trial_cubic(x,law='independent'):
    # T^{-1} sum of the column-wise third central moment numerators.
    n,t,k=x.shape[-3:]
    m=repeat_tables(x,law)
    a,b,c=[m[(0,i)][...,0,:]for i in (1,2,3)]
    A=a.sum(-2);B=b.sum(-2);C=c.sum(-2)
    U=C
    V=B*A-(a*b).sum(-2)+C
    W=A**3-3*(a*a).sum(-2)*A+2*(a**3).sum(-2)+3*(V-C)+C
    return (U-3*V/t+2*W/t**2).sum(-1)/t
