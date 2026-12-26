"""S311. Exact complete stimulus-pairing averages via contractions.

Fix n>=2k stimulus rows in two views X and Y. Subtract each column's
mean per view. Choose a uniform ordered list of 2k *distinct* rows,
put successive pairs through (row_a-row_b)/sqrt(2) in both views.
Each pair has two slots, outgoing X and incoming Y. Connect each
outgoing slot to the next incoming slot in the chosen trace cycle,
taking an inner product for each connection. A list of cycles allows
products of traces. A sign-free flip exchanges X and Y on both slots
of a selected pair. Averaging flips estimates powers of the symmetric
part of the population cross-covariance. All orientations agree at
the mean for independent record errors and identical clean views.
Flipping slots is not a plug-in symmetrization of a noisy cross Gram.

Algorithm. In the difference expansion each pair's two slots either
use the same endpoint (two ways, positive), or different endpoints
(two ways, negative). The factors of two cancel the normalization.
For the subset S of pairs using the same endpoint the result is a
sum over 2k-|S| distinct indices divided by (n)_{2k-|S|}, the falling
factorial. The sign is (-1)^(k-|S|). Unused endpoints have integrated
out. Apply inclusion-exclusion on equality partitions of the remaining
indices. For a block of b indices the coefficient is (-1)^(b-1)(b-1)!,
e.g. by counting signed permutations with that cycle support. Every
block containing just one ORIGINAL slot contributes zero because the
column means vanish. The final partition pi of the original 2k slots
therefore has no singleton and at most k blocks. For each B in pi, let
l_B count pairs lying completely inside B. Pick u_B of these pairs
to belong to S. The contribution has sign (-1)^(k-|pi|), magnitude

  prod_B binom(l_B,u_B) (|B|-u_B-1)! / (n)_{2k-sum u_B}.

Multiply by the tensor-network contraction with a free summed row
index for each B, and sum. The computation depends on equality
patterns at fixed k, not on enumerating stimulus matchings. We merge
isomorphic contractions and precompute integer coefficient arrays.
For orders two through four all such graphs have treewidth at most
two (a K4 minor would require six edges). A suitable elimination order
uses at most cubic time and quadratic memory in n. We also include a
fast specialized order-two path. No large-k complexity guarantee.

Special case. For k=2 the directed version L_D is spectral_bridge.py.
Its alternate orientation L_F connects the X slots across pairs and
the Y slots across pairs. In that formula replace B by tr(XX' YY')/n^2,
D by sum_i ||X_i||^2||Y_i||^2/n, A by tr(XX')tr(YY')/n^2, and U by B.
It estimates squared Frobenius norm of the paired cross covariance.
Their equal average estimates tr(sym(C)^2) at population level. All
three have identical expectations for any fixed clean panel with
independent cell errors. Their difference is not a fixed rank signal.
"""
import numpy as np
from functools import lru_cache
from itertools import combinations,permutations,product
from math import comb,factorial,prod
from collections import defaultdict
from spectral_bridge import bridge,gram_values,center

def restricted(v):
    """Partitions with no singleton, in increasing order of least member."""
    if not v:
        yield ()
        return
    i=v[0]
    for s in range(1,len(v)):
        if len(v)-1-s==1:continue
        for z in combinations(v[1:],s):
            w=tuple(j for j in v[1:]if j not in z)
            for f in restricted(w):yield ((i,)+z,)+f

def coef(blocks,k):
    t=[(-1)**(k-len(blocks))]
    for b in blocks:
        m=sum(i%2==0 and i+1 in b for i in b)
        v=[comb(m,j)*factorial(len(b)-j-1) for j in range(m+1)]
        res=[0]*(len(v)+len(t)-1)
        for i,x in enumerate(t):
            for j,y in enumerate(v):res[i+j]+=x*y
        t=res
    return t

def connections(orders):
    k=sum(orders);q=[];b=0
    for j in orders:
        if j<=0:raise ValueError('positive orders only')
        q.extend((2*i,2*(i+1)+1)for i in range(b,b+j-1))
        q.append((2*(b+j-1),2*b+1));b+=j
    assert sorted(i for z in q for i in z)==list(range(2*k))
    return q
@lru_cache(None)
def perms(n):return tuple(permutations(range(n)))
def canonical(blocks,edges,swap):
    idx={v:i for i,b in enumerate(blocks)for v in b}
    a=[(swap[i//2]^(i%2),idx[i],swap[j//2]^(j%2),idx[j])for i,j in edges]
    def entry(t):
        out=[]
        for x,i,y,j in a:
            ii,jj=t[i],t[j]
            if (x,ii)<=(y,jj):out.append((x,y,ii,jj))
            else:out.append((y,x,jj,ii))
        return tuple(sorted(out))
    return min(map(entry,perms(len(blocks))))
@lru_cache(None)
def plan(orders,rule='directed'):
    k=sum(orders);edges=connections(orders)
    if rule=='directed':swaps=[(0,)*k]
    elif rule=='symmetric':swaps=list(product([0,1],repeat=k))
    elif isinstance(rule,tuple)and len(rule)==k and all(x in (0,1)for x in rule):swaps=[rule]
    else:raise ValueError('orientation')
    terms=defaultdict(lambda:[0]*(k+1))
    for blocks in restricted(tuple(range(2*k))):
        a=coef(blocks,k)
        for w in swaps:
            z=terms[canonical(blocks,edges,w)]
            for i,h in enumerate(a):z[i]+=h
    return len(swaps),tuple((q,tuple(w))for q,w in sorted(terms.items())if any(w))
def grams(orders,x,y,rule):
    x=center(x);y=center(y)
    if x.shape!=y.shape or x.ndim!=2:raise ValueError('matrix')
    if len(x)<2*sum(orders):raise ValueError('too few stimuli')
    g=x@y.T
    r={(0,1):g,(1,0):g.T}
    if rule!='directed':r.update({(0,0):x@x.T,(1,1):y@y.T})
    return r
def contraction(z,G):
    args=[]
    for u,v,i,j in z:args.extend((G[u,v],[i,j]))
    return np.einsum(*args,[],optimize='greedy')
def average(G,orders,rule='directed',cache=None):
    """G has centered trial Grams. The dictionary cache belongs to exactly one G."""
    k=sum(orders);n=len(G[0,1])
    if not k or n<2*k:raise ValueError('budget')
    norm,terms=plan(tuple(orders),rule)
    scale=[1/prod(range(n-2*k+j+1,n+1))for j in range(k+1)]
    if cache is None:cache={}
    v=0.
    for z,w in terms:
        if z not in cache:cache[z]=contraction(z,G)
        v+=cache[z]*sum(q*h for q,h in zip(w,scale))
    return v/norm

def paired_power(x,y,orders,rule='directed'):
    return average(grams(orders,x,y,rule),orders,rule)
def quartic_grams(g,u,v):
    """Trial Grams XY', XX', YY' separately centered. Last two axes are rows."""
    n=g.shape[-1]
    ld=gram_values(g)[...,-1]
    ud=u.diagonal(axis1=-2,axis2=-1);vd=v.diagonal(axis1=-2,axis2=-1)
    B=np.sum(u*v,axis=(-2,-1))/(n*n)
    A=ud.mean(-1)*vd.mean(-1);D=(ud*vd).mean(-1)
    lf=bridge(A,B,D,n,B)
    return np.stack([ld,lf,.5*(ld+lf)],-1)
def quartic(x,y):
    x=center(x);y=center(y)
    return quartic_grams(x@y.swapaxes(-1,-2),x@x.swapaxes(-1,-2),y@y.swapaxes(-1,-2))

