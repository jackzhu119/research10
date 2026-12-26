"""S296. Positive unequal trial gains: the exact sign obstruction and an odd witness.

For K>=3 named items, T>=3 trials, mean panel
    Y_tj = u_t + v_j + a_t 1[j=c_t] theta,    a_t > 0
with unrestricted additive offsets. Work in a scalar projection, or
after recovering the response line by a second moment. A global scale
can be absorbed in the gains. This is a model for the means, independent
of noise. Common positive gains per *view* can also be absorbed when
taking independent multilinear products. Gain profiles varying between
views require an additional assumption.

1. Opposite sign. If a positive mean can be written with negative gain
signs, a_t e_{c_t} + b_t e_{d_t} is the same vector for every t modulo
constant vectors, b_t>0. Each sparse vector has minimum zero because
K>=3. Their minima fix the additive ambiguity. Thus all labels belong
to a common support of size <=2. With two, each coefficient is fixed
for that label. Conversely, for one label choose b_t=M-a_t with
M>max a_t. For two with constant gain per label choose the other label
and its gain. K=2 always aliases by complementing the label, and T<=2
cannot contain three different labelled-gain combinations of this kind.

2. A certificate. Double-center the scalar matrix to Z. With R=Z'Z/T,
S=(Z.^2)'Z/T, set
    F = tr(R) tr(S) + <R,S> - 2 sum_j R_jj sum_l S_lj.
This costs O(T K^2) without forming any trial triples or fifth-order
arrays. For three rows x,y,z of Z, let W_i be 3 times that row minus
x+y+z. Put Q_i=sum_j W_ij^2, U_i=sum_j W_ij^3 and
    G=5 sum_i Q_i sum_i U_i - 6 sum_i Q_i U_i.
For three iid rows drawn uniformly with replacement, expansion gives
E G=972 F. Indeed the scalar row mixing is M=3I-11'. For factor-row
indices r=(r1,...,r5) the coefficient is
   5 sum_i M_i,r1 M_i,r2 sum_l M_l,r3 M_l,r4 M_l,r5
   -6 sum_i product_k M_i,rk.
Singleton terms vanish by centering. Summing coefficients by partitions:
all equal 0, first two together against last three 972, mixed 2+3
pair 972, pair among last three -1944. These are respectively the
terms of F above. Three collinear rows give G=0 by the scalar identity
6 sum q_i^5=5 sum q_i^2 sum q_i^3 when sum q_i=0. In particular triples
with repeated indices vanish, so
    F = sum over unordered triples G/(162 T^3).

For a label triple with positive gains a,b,c and theta=1, direct
expansion gives G=(162/K) P. For three different labels,
    P=(K-2) sum_{a!=b slots} a^3 b^2 + 2abc(a^2+b^2+c^2+ab+bc+ca).
With the first two labels equal and the third different,
    P=(K-2)c^2(a-b)^2(a+b+c).
For one label P=0. All terms are nonnegative and at least one is
positive precisely outside the alias class. For arbitrary theta,
multiply by theta^5. At equal positive gains a, P=6K a^5 for three
distinct labels, zero otherwise. Thus F equals the collision-free
probability of S294 times a^5 theta^5. The first nonzero order in
a *given* stochastic experiment need not be five.

3. Minimal degree for universal strict polynomial orientation.
A rule required to have the correct strict sign everywhere off the
alias set may be restricted to centered inputs, antisymmetrized and
averaged over all row and column permutations without losing its
property. Linear terms vanish. The only invariant cubic there is a
multiple of sum Z_ij^3: expand each row and column coincidence type
by inclusion-exclusion and use zero sums to kill singleton indices.
This cubic has both signs on identifiable positive panels. Take T-1
rows with label 1, gain 1, one with label 2 and gain tending to zero.
The limiting cubic factors into the negative skew of a frequent
indicator, times the positive skew of a single item among K. Perturb
one of the repeated gains slightly to leave the alias class. Reverse
the large vs small gains to obtain positive skew. Thus degree <=4
cannot work for arbitrary positive gains. The claim is about polynomial
witnesses, not all estimators or the number of replicates necessary
under a particular noise law.
"""
import numpy as np
from itertools import combinations,product,permutations
from functools import lru_cache
from math import factorial

def residual(x):
    x=np.asarray(x,dtype=float)
    if x.ndim<2 or min(x.shape[-2:])<2:raise ValueError('panel shape')
    return (x-x.mean(-2,keepdims=True))-(x.mean(-1,keepdims=True)-x.mean((-2,-1),keepdims=True))
def cubic(z):
    return (z**3).sum((-2,-1))/z.shape[-2]
def fifth(z):
    """Last two dimensions are trials and items of a centered matrix."""
    n=z.shape[-2]
    H=z.swapaxes(-1,-2)@z
    C=(z*z).swapaxes(-1,-2)@z
    q=H.diagonal(axis1=-2,axis2=-1)
    y=q.sum(-1)*C.trace(axis1=-2,axis2=-1)+(H*C).sum((-2,-1))-2*(q*C.sum(-2)).sum(-1)
    return y/(n*n)
def witness(x):return fifth(residual(x))
def triple(z):
    """Unordered three-row expression, also for arbitrary centered data."""
    W=3*z-z.sum(-2,keepdims=True)
    Q=(W*W).sum(-1);U=(W**3).sum(-1)
    return 5*Q.sum(-1)*U.sum(-1)-6*(Q*U).sum(-1)
def coefficient(k,labels,gains):
    a,b,c=map(float,gains)
    i,j,l=labels
    if i==j==l:return 0.
    if len(set(labels))==3:
        return (k-2)*sum(x**3*y*y for x,y in permutations((a,b,c),2))+2*a*b*c*(a*a+b*b+c*c+a*b+b*c+c*a)
    if i==l:b,c=c,b
    if j==l:a,c=c,a
    return (k-2)*c*c*(a-b)**2*(a+b+c)
def mass(labels,gains,k):
    y=np.asarray(labels);a=np.asarray(gains,float)
    if y.shape!=a.shape or a.ndim!=1 or y.min()<0 or y.max()>=k or (a<=0).any():raise ValueError('shape or gain')
    return sum(coefficient(k,y[list(i)],a[list(i)])for i in combinations(range(len(a)),3))/(k*len(a)**3)

@lru_cache(None)
def signs(d):
    return np.array([(1,)+s for s in product((-1,1),repeat=d-1)],float)

def polar(x,order=5):
    """Mixed moment of exactly 'order' conditionally independent panels.
    x has shape (..., views, trials, items). Center each panel first.
    The sign-sum extracts the coefficient involving every argument once.
    """
    if order not in (3,5)or x.shape[-3]!=order:raise ValueError('view count')
    fn=fifth if order==5 else cubic
    out=0.
    a=signs(order)
    for s in a:out+=np.prod(s)*fn(np.einsum('...rtk,r->...tk',x,s))
    return out/(factorial(order)*len(a))
def mixed(centered_views,ix):
    indices=np.asarray(ix)
    if indices.ndim!=2 or not len(indices):raise ValueError('indices')
    if (np.diff(np.sort(indices),axis=1)==0).any():raise ValueError('repeated view')
    d=indices.shape[1]
    return np.mean([polar(centered_views[...,a,:,:],d)for a in indices],axis=0)
