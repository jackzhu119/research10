"""S351. Exact contrast support and shortest balanced cyclic designs.

A display is (a,a) or (a,sigma[a]), where sigma is a fixed derangement.
A row concatenates k consecutive displays, each on two features. Give
arbitrary means to rows sharing ANY symbol across displays. On other
rows model the conditional expectation as theta times the product of
k equality indicators plus arbitrary functions of every proper subset
of the 2k features. A weight rule on unique rows must vanish on each
contaminated row, have zero margins omitting each of the 2k features,
and sum to 1 on the all-equal-within-display rows. This last constraint
fixes all congruency-cell totals to +/-1. The span test is necessary
even without a linear estimator restriction: if infeasible, two mean
models can have the same law but different theta.

FACTORISATION. With all other displays fixed, treat a pair as an edge
in a bipartite graph. A zero margin forces equal and opposite weight
on the two incident edges at each vertex, using weight zero for every
missing edge. The graph is the disjoint union of even cycles, one per
cycle of sigma. A nonzero weight forces a nonzero value all around the
entire cycle. Iterate for every display. Thus any nonzero weight forces
the complete cartesian product of k cycles with signs equal to a common
multiplier times the product of +/- congruencies. The cycles must be
distinct: otherwise some forced row has cross-display identity reuse.
Conversely each complete product satisfies every margin. These have
disjoint supports, so their number is the exact nullity before setting
normalization, including when there are no complete products. This is
for UNIQUE rows; repeated observations admit extra zero-sum contrasts.

PRECISION AND LOSS. In a complete product b, L_b is the product of the
cycle sizes, S_b the sum over its unique cells of inverse multiplicity.
For a multiplier t_b the minimum sum of squares after splitting repeated
rows is S_b t_b^2, with sum L_b t_b=1 required. Hence the information
for independent equal variance observations is sum L_b^2/S_b and the
minimum norm weight splits each cell evenly. It achieves L1 mass 2^k.
The minimum number of arbitrary window deletions that can destroy all
identification is the sum over products of their smallest multiplicity.
Each deletion refers to one observed k-window, not a raw trial that
might interrupt k windows. Reweighting cannot repair outcome-dependent
selection bias, nor does the norm compute the variance of serial data.

SHORTEST BALANCED SEQUENCE. Take m cycles of size d each, m>=k>=2.
Every cyclic k-window must have disjoint symbols across displays.
Require equal counts of all 2dm displays and constant absolute weight
with the product sign on every window. The factorisation then forces
constant integer multiplicity in each used ordered cycle product.
For a fixed first display each product containing it at that position
costs a multiple of (2d)^(k-1) occurrences. Therefore N is a positive
multiple of m (2d)^k. For N windows, the above minimum number of lost
windows is N/(2d)^k, so surviving r arbitrary losses with refitting
requires at least ceil((r+1)/m) such units.

Construction: pick a cyclic order of the m components and include every
ordered k-word compatible with its consecutive k phases. Regard words
as directed edges from their (k-1)-prefix to their (k-1)-suffix. Every
node has 2d entrances and exits. Strong connectivity follows by advancing
enough full turns and choosing the desired final (k-1) symbols. Traverse
an Euler tour once, or repeat edges for the required robustness. Linear
use adds k-1 warm-up displays. The k-window contrasts now cost 4^k in
N times squared norm, the global lower bound by Cauchy-Schwarz. No
claim of uniform independent assignments: macro-phases are predictable.
Random rotation balances position marginally. Validity requires the
stated finite context mean model. Conditional effects of more remote
labels, omitted response features, selection and drift remain concerns.
"""
from collections import defaultdict,Counter
from dataclasses import dataclass
from itertools import product
from math import prod
import numpy as np
def cycles(sigma):
    s=np.asarray(sigma)
    if s.ndim!=1 or not len(s) or s.dtype.kind not in 'iu' or not np.array_equal(
            np.sort(s),np.arange(len(s)))or np.any(s==np.arange(len(s))):
        raise ValueError('a derangement is required')
    seen=set();c=[]
    for a in range(len(s)):
        if a in seen:continue
        block=[]
        while a not in seen:
            block.append(a);seen.add(a);a=int(s[a])
        c.append(tuple(block))
    return tuple(c)
def rotation(sizes):
    sig=[]
    for d in sizes:
        if int(d)!=d or d<2:raise ValueError('size')
        j=len(sig);sig.extend(list(range(j+1,j+d))+[j])
    return np.array(sig)
def components(sigma):
    return [tuple((a,int(b))for a in g for b in (a,sigma[a]))for g in cycles(sigma)]
def feature(x):
    return np.all(x[:,::2]==x[:,1::2],axis=1).astype(float)
def signs(x):
    return np.prod(np.where(x[:,::2]==x[:,1::2],1,-1),axis=1)
def separated(x):
    x=np.asarray(x);k=x.shape[1]//2
    good=np.ones(len(x),bool)
    for i in range(k):
        for j in range(i):
            good&=np.all(x[:,2*i:2*i+2,None]!=x[:,None,2*j:2*j+2],axis=(1,2))
    return good
def certify(x,w,tolerance=1.e-8):
    assert w.shape==(len(x),)
    assert np.isfinite(w).all()
    assert np.all(np.abs(w[~separated(x)])<tolerance)
    np.testing.assert_allclose(w@feature(x),1.,atol=tolerance)
    for j in range(x.shape[1]):
        _,z=np.unique(np.delete(x,j,axis=1),axis=0,return_inverse=True)
        assert np.max(np.abs(np.bincount(z.ravel(),weights=w)))<tolerance
@dataclass(frozen=True)
class Factor:
    products:int
    distinct:int
    informative:int
    min_losses:int
    information:float
    w:np.ndarray|None
def factor(x,sigma):
    x=np.asarray(x)
    if x.ndim!=2 or x.shape[1]<2 or x.shape[1]%2 or x.dtype.kind not in 'iu':
        raise ValueError('pair matrix')
    k=x.shape[1]//2
    c=cycles(sigma)
    lookup={a:i for i,g in enumerate(c)for a in g}
    cells=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(x.tolist()):
        if not all(a in lookup and b in (a,sigma[a])for a,b in zip(r[::2],r[1::2])):
            raise ValueError('outside display graph')
        g=tuple(lookup[a]for a in r[::2])
        if len(set(g))==k:cells[g][tuple(r)].append(i)
    rank=loss=n=0;info=0.;out=np.zeros(len(x))
    for g,z in cells.items():
        L=prod(len(c[a])for a in g)
        if len(z)!=2**k*L:continue
        rank+=1;loss+=min(map(len,z.values()))
        S=sum(1/len(f)for f in z.values())
        info+=L*L/S
        for f in z.values():out[f]=L/(S*len(f));n+=len(f)
    w=out*signs(x)/info if rank else None
    return Factor(rank,len(set(map(tuple,x))),n,loss,info,w)
def shortest(m,d,k,losses=0):
    if not all(isinstance(i,(int,np.integer))for i in (m,d,k,losses)) or d<2 or k<2 or m<k or losses<0:
        raise ValueError('invalid or infeasible design')
    return (1+losses//m)*m*(2*d)**k
def schedule(m,d,k,losses=0,seed=0):
    n=shortest(m,d,k,losses)
    r=1+losses//m
    rng=np.random.default_rng(seed)
    g=components(rotation([d]*m))
    bins=defaultdict(list)
    phase=rng.permutation(m)
    for i in range(m):
        for w in product(*(g[phase[(i+j)%m]]for j in range(k))):
            bins[w[:-1]].extend([w[1:]]*r)
    for q in bins.values():rng.shuffle(q)
    stack=[next(iter(bins))];tour=[]
    while stack:
        v=stack[-1]
        if bins[v]:stack.append(bins[v].pop())
        else:tour.append(stack.pop())
    assert len(tour)==n+1 and tour[0]==tour[-1]
    y=np.array([q[0] for q in tour[:0:-1]],int)
    return np.roll(y,int(rng.integers(n)),axis=0)
def words(y,k):
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<k:raise ValueError('displays')
    return np.hstack([np.roll(y,-i,axis=0)for i in range(k)])
