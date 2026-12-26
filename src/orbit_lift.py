"""S369. Two independent permutation passes identify every symmetric
centered polynomial up to total degree n+1 (and some above this range).

Assumptions exactly as in orbit_spectrum. Nuisance arrays are arbitrary
fixed additive time-by-feature effects, independent of the two uniform
permutations, and may be conditioned on jointly. No independence or
equality in distribution of their rows, no normality or iid item
sampling. Estimation is from the two matched readings alone after
within-pass centering. No conditional claim given the realized orders.
The algebra uses ordinary set partitions, permutation invariants,
Reynolds projection, harmonic products, and the multisymmetric power
sums (e.g. Vaccarino 10.5802/aif.2111, Rydh 10.5802/aif.2312). Avoids
using a stable-ring assertion outside its range.

d labeled slots each receive one arbitrary feature coordinate. A degree
d row-symmetric monomial average is a pairing with a tensor constant
on each joint row-equality pattern. D_pi is the tensor 1 if indices
coincide WITHIN each block of a partition pi of these d slots, with
no restriction between blocks. Products of the corresponding row sums
span all symmetric polynomial targets by inclusion-exclusion. Project
every slot onto the subspace orthogonal to constant rows by P. Denote
C_pi=P^{tensor d}D_pi; singleton blocks then vanish. The remaining
C_pi span all permutation invariant tensors on centered slots.

For n>=d the D_pi are independent: exact-pattern indicators form a
basis and inclusion is triangular. Each C_pi with no singleton equals
D_pi plus a combination of terms with a singleton before projection.
Thus the C_pi without singletons are independent, and their Gram
matrix K is invertible. For n=d-1 exactly the all-distinct pattern is
absent. The unique D relation is the all-distinct inclusion-exclusion
sum with coefficient product_B (-1)^{|B|-1} (|B|-1)! on pi. In
particular its one-block coefficient is nonzero. Project away the
singletons. Deleting the one-block pivot gives an independent centered
basis by the same triangular argument. (At n=1 there is only zero
centered signal.) This proves the n+1 extension.

Let H_pi=sum_sigma (K^{-1})_{pi,sigma} C_sigma be the dual basis.
Choose for EACH pi a coloring of slots by X,Y such that EVERY block
of pi contains both colors. Any such coloring works; a balanced one
exists by splitting each block as evenly as possible. H_pi applied to
these slots has expectation H_pi applied to the clean M slots. Indeed
expand in the two permuted nuisance arrays. If any nonempty subset of
slots is replaced by nuisance, average those from one pass first. Their
moment tensor is invariant under permutations of item index, hence a
linear combination of D_alpha on JUST those slots. Holding the other
slots fixed, H_pi contracts to zero with every such term: its partial
contraction with D_alpha is invariant on the complementary slots, so
it suffices to test it against every D_beta there. The resulting full
partition has a monochromatic block, hence is not pi, nor the removed
one-block pivot (both colors are in use). Its inner product with H_pi
is zero. Singleton blocks vanish by centering. This proves exact
conditional unbiasedness for arbitrary feature labels on ALL slots.
Finally C_rho = sum_pi K_{rho,pi} H_pi, also for a removed target
index. Use a possibly DIFFERENT coloring in each term and add linearly.
This is an executable estimator specification for every centered target.
One view cannot identify a nonconstant symmetric polynomial: with
M=0 put any centered panel in the nuisance, then compare it with each
noiseless permuted realization as M. No such assertion is made if the
random draw itself, timeline or ancillary measurements are observed.

Implementation uses exact integer Gram entries scaled by n^d. In
<K_rho,C_pi> (K_rho here denotes the raw D_rho), expand each projection
entry as equality minus 1/n. With a retained subset of equality edges
the number of index assignments is n to the number of components in
the bipartite incidence graph on blocks. For spectral targets, row
pairing rho links the two slots of each second moment. The other
pairing identifies feature indices around a trace or several traces.
After summing over feature labels each term is a small contraction of
row Gram matrices. The number of patterns depends on d, not array
size. The balanced-color and minimum-coefficient choices are distinct.
Neither this range nor unbiasedness asserts a low finite-sample risk.
"""
from functools import lru_cache
from math import factorial,prod,comb
from fractions import Fraction
from itertools import product,combinations,permutations
from collections import defaultdict
import numpy as np
from complete_moment import restricted,connections,contraction
from spectral_bridge import center

@lru_cache(None)
def partitions(d):
    return tuple(restricted(tuple(range(d))))
def choose_basis(n,d):
    if n<max(2,d-1)or d<2:raise ValueError('stable construction requires n>=d-1 and n>=2')
    return tuple(x for x in partitions(d)if n>=d or len(x)>1)
@lru_cache(None)
def colors(pi):
    d=sum(map(len,pi))
    return tuple(tuple(int(j in b)for j in range(d))for b in combinations(range(d),d//2)
                 if all(0<sum(i in b for i in c)<len(c)for c in pi))
def labels(p):
    y=[None]*sum(map(len,p))
    for i,b in enumerate(p):
        for v in b:y[v]=i
    return y
@lru_cache(None)
def polynomial(p,q):
    # coefficients of n^d * <C_p,C_q>. Rotate signs through direct
    # deletion/contraction of the d projection factors.
    a=labels(p);b=labels(q);d=len(a);m=len(p)+len(q)
    h=[0]*(d+m+1)
    def add(j,parent,num,sgn):
        if j==d:
            h[j+num+len(set(parent))]+=sgn
            return
        add(j+1,parent,num-1,-sgn)
        l=parent[a[j]];r=parent[len(p)+b[j]]
        add(j+1,tuple(l if v==r else v for v in parent),num,sgn)
    add(0,tuple(range(m)),0,1)
    return tuple(h)
def gram(p,q,n):
    # n^d times actual Gram
    return sum(t*n**i for i,t in enumerate(polynomial(p,q))if t)
def rational(x):return Fraction(int(x.numerator),int(x.denominator))
@lru_cache(None)
def basis(n,d):
    from flint import fmpz_mat
    P=choose_basis(n,d)
    G=fmpz_mat([[gram(p,q,n)for q in P]for p in P])
    A=G.inv()
    Q=G*A
    assert all(Q[i,j]==int(i==j) for i in range(len(P)) for j in range(len(P)))
    return P,tuple(tuple(rational(A[i,j])for j in range(len(P)))for i in range(len(P)))
def weights(n,rho):
    d=sum(map(len,rho));P,A=basis(n,d)
    for pi,row in zip(P,A):
        z=gram(rho,pi,n)
        if z:
            for sig,u in zip(P,row):
                if u:yield pi,sig,z*u
def graph(sig,c,edges):
    l=labels(sig)
    def code(s):
        pairs=[]
        for a,b in edges:
            i,j=s[l[a]],s[l[b]];u,v=c[a],c[b]
            if (i,u)>(j,v):u,v,i,j=v,u,j,i
            pairs.append((u,v,i,j))
        return tuple(sorted(pairs))
    return min(code(z)for z in permutations(range(len(sig))))
@lru_cache(None)
def plan(n,orders,rule='all'):
    k=sum(orders);d=2*k;edges=connections(orders)
    rho=tuple((j,j+1)for j in range(0,d,2))
    D=defaultdict(Fraction)
    for pi,sig,h in weights(n,rho):
        a=colors(pi)
        if rule=='first':a=a[:1]
        elif rule!='all':raise ValueError('rule')
        for c in a:D[graph(sig,c,edges)]+=h/(len(a)*n**k)
    return tuple((g,v)for g,v in sorted(D.items())if v)
def apply(x,y,orders=(3,),rule='all'):
    x=center(x);y=center(y)
    if x.ndim!=2 or x.shape!=y.shape:raise ValueError('panels')
    G={(i,j):u@v.T for i,u in enumerate((x,y))for j,v in enumerate((x,y))}
    return sum(float(a)*contraction(z,G)for z,a in plan(len(x),tuple(orders),rule))
def clean(M,orders):
    x=center(M)
    S=x.T@x/len(M)
    return prod(np.trace(np.linalg.matrix_power(S,k))for k in orders)
def labeled(x,y,rho,row,rule='all'):
    # Generic demonstration. Slots may select any feature columns.
    x=center(x);y=center(y);D=np.stack([x,y])
    d=len(row)
    if sum(map(len,rho))!=d:raise ValueError('degree')
    @lru_cache(None)
    def word(sig,c):
        return prod(np.prod([D[c[j],:,row[j]]for j in g],axis=0).sum()for g in sig)
    v=0.
    for pi,sig,w in weights(len(x),rho):
        a=colors(pi)if rule=='all'else colors(pi)[:1]
        v+=float(w)/len(a)*sum(word(sig,c)for c in a)
    return v
