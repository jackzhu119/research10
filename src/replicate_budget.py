"""S304. The per-trial degree, not total degree, as a replicate budget.

Let f of T vector means be a homogeneous polynomial of degree d>=1,
invariant under a common translation and under permutations of trials.
Let m be its maximum degree in the vector of any one trial. Let h be
the maximum number of different trials occurring in a monomial.
Observe Y_ir = mu_i + b_r + e_ir with arbitrary unknown vector offsets
b_r and independent zero-mean vector errors across the cells (i,r).
Coordinates within one cell can be arbitrarily dependent. Require
unbiasedness for all means and all compactly supported such errors.

Theorem. At least m repeated measurements per trial are necessary,
even with no offsets and unrestricted estimators. Exactly m suffice
if T>=min(d,h+ceil(d/m)), with one product term never using an observation
twice and with sample-level invariance to every b_r. Arbitrary shifts
common to the item coordinates within a cell can also be projected out
first if the estimand ignores them. This is a sufficient panel size,
not a generally necessary one. The argument applies degree by degree
for nonhomogeneous polynomials.

Lower bound. Freeze other trials deterministically and vary the law
at the trial of maximal degree along a line segment between two
vectors chosen so the target has degree m (choose the other means
and endpoints generically). Use iid Bernoulli mixtures on these two
vectors. The expectation of any statistic of R observations has
degree <=R in the mixing weight.

Upper bound. Polarize f to a symmetric d-linear form on T-by-K
panels. For any fixed list of item indices, the coefficient tensor in
trial indices is constant on the tuples having the same equality
partition pi. Give it the coordinate q_pi equal to that coefficient
times (T)_{#blocks}, so q multiplies a trial-permutation *average*.
Nonzero q require <=h blocks, each of size <=m. Translation invariance
says each slot vanishes when set to a common row value. In these
coordinates that is exactly
    sum_{pi deleting slot k gives rho} q_pi = 0
for each k,rho. Indeed deletion maps an average onto the average for
the restricted partition. The equations do not depend on T when T>=h.
The same q therefore defines a centered multilinear kernel on h rows,
whose average over ordered h-subsets is the original functional.

Choose ceil(d/m) extra rows distinct from the h primary rows. Assign
one extra reference row per slot, each used at most m times. Because
the localized kernel annihilates a common vector in each slot, one may
subtract that reference mean throughout that slot, before expansion.
For every resulting monomial the d primary-reference pairs form a
bipartite multigraph of maximum degree at most m. Color its edges with
m colors (one constructive proof pads to an m-regular bipartite graph
then repeatedly uses a perfect matching). Use the color as repeat and
subtract measured endpoints. Every b_r cancels. The coloring may vary
by monomial since all colors have identical mean differences. Every
product uses distinct cells, so expectation factorizes for arbitrary
coordinate noise. The average of the resulting statistics works, as
does an independently sampled assignment with known averaging law.

Smaller designs. For T>=d lift the target using the same normalized
partition coefficients to any U>=max(T,h+ceil(d/m)). Construct the
estimator there, and symmetrize it in trials. For any fixed ordered
list of repeat and item coordinates its degree-d coefficients again
have the normalized trial-partition description. Replace those orbit
averages by the same averages on T rows. No partition can use >d
rows. Sample shift invariance (the same deletion equations at each
repeat), absence of repeated cells (a zero pattern) and equality of
the expectation tensor (summation over ordered repeat assignments)
are preserved. This also explains why a proof on a large design
does not transfer unchanged to panels with fewer than d rows.

Finite verification. A required kernel can be expressed by invariant
cell-distinct estimators iff its q belongs to the sum of the following
spaces over all assignments of slots to m repetition groups. Each space
is cut out by the deletion equations and supported on partitions
meeting every group in blocks of size at most one. This is necessary
by symmetrizing the rule in rows and expanding ordered slots, sufficient
by linearity. The full space calculation lets slots carry different
item indices. It therefore tests all targets, not just a basis of
univariate power sums. Every linear obstruction can be realized by
using distinct output coordinates for the ordered slots. When T<d,
a zero entry in the sweep means there is no such target of that order.

Among invariant multi-affine homogeneous estimators of a *given*
tensor Q, let P_c orthogonally project to the space for the ordered
repeat assignment c in the ambient inner product (weights
1/(T)_{#blocks} on q). At a common-covariance null the minimum-variance
assignment is P_c (sum_s P_s)^+ Q, by the same orthogonality argument
as S303. Projections act on trial slots, thus commute with applying
the common item covariance to every slot. No Gaussian assumption.
"""
from itertools import product,permutations
from collections import Counter
from functools import lru_cache
import sympy as sy
import numpy as np
from drift_rank import words,canon
from design_estimability import rank

def recode(z):return canon(tuple(z))
def erase(z,i):return recode(z[:i]+z[i+1:])

@lru_cache(None)
def columns(d,t,m,h):
    return tuple(z for z in words(t,d)if len(set(z))<=h and max(Counter(z).values())<=m)

def constraints(labels):
    loc={};vals={}
    for j,z in enumerate(labels):
        for i in range(len(z)):
            k=i,erase(z,i)
            vals[loc.setdefault(k,len(loc)),j]=1
    return sy.SparseMatrix(len(loc),len(labels),vals)

def admissible(z,c):return len(set(zip(z,c)))==len(z)

def null_int(D):
    if not D.cols:return sy.zeros(0,0)
    if not D.rows:return sy.eye(D.cols)
    return D.to_DM().nullspace().to_Matrix().T

def survey(d,t,m,h=None):
    h=min(d,t)if h is None else min(h,t,d)
    labels=columns(d,t,m,h)
    D=constraints(labels)
    target=len(labels)-rank(D)
    # The estimator may use *all* t rows even if the target uses at most h.
    all_lab=columns(d,t,m,min(d,t))
    where={k:j for j,k in enumerate(all_lab)}
    E=constraints(all_lab); ext=len(all_lab)
    entries={};nc=0
    for c in words(m,d):
        if len(set(c))!=m:continue
        good=[j for j,z in enumerate(all_lab)if admissible(z,c)]
        if not good:continue
        block=null_int(E[:,good])
        for (a,b),v in block.todok().items():entries[good[a],nc+b]=v
        nc+=block.cols
    space=sy.SparseMatrix(ext,nc,entries)
    attained=rank(space)
    if h==min(d,t):joined=target
    else:
        src=null_int(D)
        sub=sy.SparseMatrix(ext,src.cols,{(where[labels[i]],j):v for (i,j),v in src.todok().items()})
        joined=rank(space.row_join(sub))
    missing=joined-attained
    if t>=min(d,h+(d+m-1)//m):assert missing==0
    return dict(d=d,T=t,m=m,h=h,dim=target,available=target-missing,missing=missing,
                ambient=ext,columns=nc,sufficient_size=min(d,h+(d+m-1)//m))

def color(row,extra,m):
    # Direct edge coloring search for small test kernels. Primary rows
    # and reference rows live on opposite sides and have disjoint names.
    if set(row)&set(extra)or len(row)!=len(extra):raise ValueError('disjoint equal-length endpoints')
    edges=list(zip(row,extra))
    if max(Counter(row+extra).values())>m:raise ValueError('degree')
    used={k:set()for k in row+extra};result=[]
    def step(i):
        if i==len(edges):return True
        x,y=edges[i]
        for r in range(m):
            if r in used[x]or r in used[y]:continue
            used[x].add(r);used[y].add(r);result.append(r)
            if step(i+1):return True
            used[x].remove(r);used[y].remove(r);result.pop()
        return False
    if not step(0):raise AssertionError('edge coloring')
    return tuple(result)

def kernel(q,m,h,primary,reference,y,items):
    """One LOCAL h-row ordered choice for a fixed ordered item tensor.

    Uniformly sample the primary rows without replacement and independently
    of observations. Reference choice need only avoid those rows. The
    argument q uses normalized orbit-average coefficients, as in the proof.
    """
    d=len(items)
    if len(primary)!=h or len(reference)!=(d+m-1)//m:raise ValueError('sample size')
    other=tuple(reference[j//m]for j in range(d))
    result=0.
    for z,v in q.items():
        a=tuple(primary[j]for j in z)
        r=color(a,other,m)
        values=np.stack([y[...,k,i,f]-y[...,k,j,f]for i,j,k,f in zip(a,other,r,items)],-1)
        result+=float(v)*values.prod(-1)
    return result
