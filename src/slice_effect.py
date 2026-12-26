"""S341. Randomized exchange contrasts and the observable degree spectrum.

A fresh binary assignment X has exactly m ones among n uniformly shuffled
slots. At a measurement point, let V be the positions that can affect the
response and R the h others, with |V|=L. The conditional mean response may
be an arbitrary function f(X_V). History prior to the fresh draw can be
conditioned on throughout. In applications this model of recorded outcomes
is a hypothesis. Randomization of binary labels alone does not guarantee
exclusion of later effects, unobserved item differences or selection bias.

For a set S of k focal positions in V choose k distinct partners in R.
Define the estimand by putting the binary vector w at S, 1-w at these
partners and m-k uniformly shuffled ones in the other n-2k positions,
then summing expected responses over w with sign (-1)^(k-|w|).
This holds the background distribution fixed through the comparison.
It is not the unrestricted average effect over the usual exposure law.
When future exclusion fails it is still a compensated total effect under
the stated assignment law, and can depend on which partners were chosen.

Each of the specified focal-plus-partner assignments has probability
p=C(n-2k,m-k)/C(n,m). The signed product of x_s-x_partner divided by p
is the unbiased score multiplying the response. Integrating over all
injections of partners gives, with u marks at S and z in R,

 W_S=(-1)^(k-u) (z)_{k-u} (h-z)_u / ((h)_k p),                 (1)

where (a)_b is falling factorial. This is the conditional expected
score given X_V, a variance reduction for design-only functions of X_V.
For outcomes influenced by hidden assignments or arbitrary noise scales,
averaging the random injection is still no worse in variance than drawing
ONE injection independently of the data. It need not beat every FIXED
choice. The same contrast permits subtracting any known function missing
at least one focal argument; condition on an independent fit.

For a particular observed background v in V minus S with b marked,
all 2^k focal assignments have support precisely if k<=m-b<=h. For
h<k (also m<k or n-m<k) no such background exists. Under (1) the
probability given to this background in the estimand is
C(h-k,m-k-b)/C(n-2k,m-k). The ratio of this weight to the actual
probability C(h,m-b-u)/C(n,m) for (v,w), with sign, is exactly (1).
If exclusion holds, every observable function f on this support forces
the same conditional mean coefficient. In particular under design-only
response or independent homoscedastic noise, no response-linear unbiased
coefficient has smaller second moment for this estimand. Other choices
of target population generally give other weights.

More can be measured when individual factorial comparisons fail. At
order k<=min(m,n-m) the number of independent contrasts of X_V orthogonal
to all lower degrees is

           C(L,k) - C(L,k-h-1).                               (2)

This is a consequence of classical harmonic analysis on a slice; the
application here tracks which interventions require visible exchanges.
One elementary proof: degree <=k on the full slice is the span of the
k-subset monomials (sum over supersets). They are independent. For a
vanishing combination subtract evaluations after exchanging i and j.
The k-1 problem on n-2 positions with m-1 marks gives equality of all
coefficients differing by one element, hence the common value is zero.
Averaging over permutations of R now gives one independent vector per
orbit of k-subsets. This also spans precisely visible polynomials of
degree <=k, because each averaged tail monomial is a falling factorial
of m-sum_V X divided by a constant. The number of orbits is
sum_{a=0}^h C(L,k-a). Subtract the order k-1 count to obtain (2).

Products of k disjoint assignment differences span the full orthogonal
increment. Each annihilates lower degrees by a transposition. For
independence of enough products, take each increasing list of high
endpoints b_1<...<b_k with b_j>=2j (one-based). Greedily pair each with
a smaller unused index outside the list. The corresponding monomials on
the high endpoint sets are distinct leading terms in colex order. The
reflection principle counts C(n,k)-C(n,k-1) such lists. Averaging these
products over R spans the visible increment. Hidden-hidden pairs vanish.
At least max(0,k-h) pairs must therefore exchange two VISIBLE positions.
When h>=k, (1) for all k-subsets is a dual basis to the visible monomials
of exact degree k: the contrast on x_T equals 1 if T=S and 0 otherwise.
More generally (2) counts independent joint contrasts, not separate
unconditional effects of each position.
"""
from itertools import combinations,product
from math import comb
import numpy as np

def choose(n,k):return comb(n,k)if n>=0 and 0<=k<=n else 0
def falling(a,k):
    a=np.asarray(a)
    if np.any(a<0):raise ValueError('negative count')
    w=np.ones_like(a,dtype=float)
    for i in range(k):w*=a-i
    return w
def assignments(n,m):
    if not 0<=m<=n:raise ValueError('quota')
    x=np.zeros((comb(n,m),n),np.int8)
    idx=np.array(list(combinations(range(n),m)),int)
    x[np.arange(len(x))[:,None],idx]=1
    return x
def dimension(n,m,L,k):
    if not 0<=m<=n or not 0<=L<=n or k<0:raise ValueError('size')
    if k>min(m,n-m):return 0
    return choose(L,k)-choose(L,k-(n-L)-1)
def quota_weight(n,m,h,k,u,z):
    if k<1 or k>min(m,n-m,h,n-h):raise ValueError('no common support')
    p=comb(n-2*k,m-k)/comb(n,m)
    u,z=np.broadcast_arrays(u,z)
    out=np.zeros_like(u,dtype=float)
    for j in range(k+1):
        q=u==j
        out[q]=(-1)**(k-j)*falling(z[q],k-j)*falling(h-z[q],j)
    return out/(falling(h,k)*p)
def score(x,S,L):
    x=np.asarray(x);n=x.shape[-1];S=list(S);k=len(S)
    if not np.isin(x,[0,1]).all()or not 0<=L<=n:raise ValueError('binary design')
    if not k or min(S)<0 or max(S)>=L or len(set(S))!=k:raise ValueError('focal')
    total=x.sum(-1);m=int(np.min(total))
    if not np.all(total==m):raise ValueError('inconsistent quotas')
    return quota_weight(n,m,n-L,k,x[...,S].sum(-1),x[...,L:].sum(-1))
def single(x,S,L):
    x=np.asarray(x);k=len(S);n=x.shape[-1];m=int(x.sum(-1).min())
    if min(m,n-m,n-L)<k:raise ValueError('insufficient partners')
    return np.prod(x[...,list(S)]-x[...,L:L+k],axis=-1)*comb(n,m)/comb(n-2*k,m-k)
def pairs(n,k):
    for high in combinations(range(n),k):
        if any(b<2*j+1 for j,b in enumerate(high)):continue
        free=[i for i in range(n)if i not in high]
        low=tuple(free[:k])
        assert all(a<b for a,b in zip(low,high))
        yield high,low
