"""S336. Sharp budgets after exact drift removal, including sparse exposure.

A fresh uniform order assigns n labels to n slots. Write K_t for the
positions whose labels an arbitrary additive nuisance at t can see.
It does not see t. Use the S328 law including exogenous randomness,
arbitrary preceding passes and conditionally centered innovations.
Require pathwise invariance under adding D A separately in each pass.
Fix known D. The basic case is a strict partial order t <* j meaning
the label at j is hidden at t. Thus K_t consists of ALL positions other
than t and its strict successors. A topological order puts all past
labels in K_t. Bounded look-ahead is the interval order in which
t <* j iff end[t] < j, even for nonmonotone ends.

Delete t as a measurement if D[t] is not in the span of its strict
predecessors' design rows. A deleted position can still be an anchor
or predictor. Among undeleted NONMAXIMAL slots let b be the longest
chain length. With fresh passes replace the budgets of S328 by these
b's: its spectral condition is still necessary and sufficient.
A single pass estimates every centered minor through order b (subject
to feature dimension). Under a constant shift and fixed horizon h
the capacity is max(0, floor((n-1)/(h+1))-1).

Hiding deleted effects
----------------------
For each deleted t choose w_t with D[t] w_t=1 and D[j] w_t=0 for
all j <* t. For identification, add to measurement j, for every
deleted t != j, the term (D[j] w_t) z_{pi[t]}. Every contributing
identity is nuisance-visible. Subtracting the single shift
D sum_t w_t z_{pi[t]}' (column-vector convention) leaves exactly
zero direct input on deleted rows, with all other direct inputs
unchanged. Independent nuisance tables and centered innovations on
the resulting means may still be adversarial. Thus in the S328 proof
only undeleted slots can contribute label degree. Maximal slots'
current identities are determined by their keys. Incomparable pairs
reveal one another. Inclusion-exclusion over these obstructions
bounds all surviving supports by chains of nonmaximal slots, hence b.
In particular the determinant of a nontrivial k by k centered submatrix
has degree k, and is impossible with a smaller single-pass budget.

Construction
------------
At each eligible t form a residual r_t by subtracting a combination
of readings at strict predecessors matching D[t]. This is invariant.
For j <* t, {j} union K_j is contained in K_t by transitivity. So the
new nuisance remains admissible. Even if residuals use shared readings,
their exterior product expands only in distinct original readings,
so conditional innovation terms vanish by the S328 argument.

Choose k eligible positions in a chain and any common strict successor a.
Multiply the ordered wedge of e_{pi[t]} - e_{pi[a]} by the transposed
wedge of residuals. Each term containing nuisance has zero expectation:
swap the last nuisance slot's label with a. No earlier nuisance can
see either, and all other direct readings are fixed. The first wedge
reverses sign. Given the k+1 labels on the chain and anchor, summing
over which is the anchor gives d d' C_k(Z)/(k+1), where d is the
alternating oriented boundary on the label set. By the S327 projection
identity the overall expectation is C_k(PZ)/C(n-1,k). Use one such
estimate per pass in the S328 construction. No variance optimum follows.

Without shifts, arbitrary visible sets containing the past are allowed,
even without transitivity. A set of slots is admissible if no earlier
key reveals a later selected position and there is a common unexposed
reference position outside the set. Sufficiency follows by the same
swap. Otherwise a mutual pair is obstructed, or the combined keys
cover every position except at most the last selected one and so
determine the whole set. The same obstruction argument gives the
maximum admissible cardinality. This last test need not characterize
a general sparse mask WITH shifts.
"""
import numpy as np
from math import comb
from itertools import combinations
from dataclasses import dataclass
from guard_linear import design
from forward_minor import rank
from sequential_minor import order

def wedge(x):
    k,n=x.shape
    if k<1 or k>n:raise ValueError('dimension')
    ix=np.array(list(combinations(range(n),k)))
    return np.linalg.det(np.moveaxis(x[:,ix],1,0))

@dataclass(frozen=True)
class Height:
    slots:tuple
    anchor:int
    usable:np.ndarray
    residual:np.ndarray
    conceal:np.ndarray
    @property
    def capacity(self):return len(self.slots)
    def estimate(self,pi,Y,k):
        pi=order(pi);n=len(pi)
        if k<1 or k>self.capacity:raise ValueError('insufficient slots')
        a=list(self.slots[:k]);L=np.eye(n)[pi]
        X=L[a]-L[self.anchor]
        r=self.residual[a]@Y
        return comb(n-1,k)*np.outer(wedge(X),wedge(r))

def poset(known,D=None):
    K,D=design(known,D)
    n=len(K);J=~K&~np.eye(n,dtype=bool)
    if np.any((J@J)&~J):raise ValueError('not a strict partial order')
    # Topological sort by predecessor count (strict increase along edges).
    topo=J.sum(0).argsort()
    ok=np.zeros(n,bool);choices=[()for _ in range(n)]
    W=np.zeros((D.shape[1],n));R=np.zeros((n,n))
    for t in topo:
        pred=np.flatnonzero(J[:,t])
        A=D[pred]
        if rank(np.vstack([A,D[t]]))!=rank(A):
            W[:,t]=np.linalg.lstsq(np.vstack([A,D[t]]),np.r_[np.zeros(len(A)),1],rcond=None)[0]
            continue
        ok[t]=True
        R[t,t]=1
        if A.size:R[t,pred]=-np.linalg.lstsq(A.T,D[t],rcond=None)[0]
        if J[t].any():
            choices[t]=max((choices[j]for j in pred),key=len,default=())+(int(t),)
    best=max(choices,key=len,default=())
    a=int(np.flatnonzero(J[best[-1]])[0])if best else -1
    np.testing.assert_allclose(R@D,0.,atol=1.e-9)
    np.testing.assert_allclose((D@W)[~K],np.diag((~ok).astype(float))[~K],atol=1.e-9)
    return Height(best,a,ok,R,W)

def sparse(known):
    K,_=design(known,None);n=len(K)
    if not np.all(K[np.tril_indices(n,-1)]):raise ValueError('past missing')
    # Longest clique on the mutual non-exposure requirement, plus anchor.
    # Exponential in general, used on small masks only.
    active=[()]
    for a in range(n):
        active.extend([s+(a,)for s in active if all(not K[j,a]for j in s)])
    best=max(active,key=len)
    return best[:-1],best[-1]
