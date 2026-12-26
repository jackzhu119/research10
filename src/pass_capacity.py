"""S328. Sharp multiple-pass budgets for centered spectral functionals.

Use sequential_minor.py's model with fresh uniform orders. A pass
may have any deterministic position-wise horizon h_t. The nuisance can
be any additive function of the earlier assignments, the following h_t
assignments, external randomness independent of the fresh order, and
previous passes. Additionally allow measurement innovations centered
given the order, that external randomness, and previous outcomes. Products
using each reading at most once then have the same conditional expectations
as without innovations, by successive conditioning starting at the last
selected position. Assume the required integrability. A pass has capacity b, the maximum number of
disjoint intervals [t,t+h_t] ending strictly before position n-1 in
zero-based indexing. This is the ordinary interval scheduling problem.
With constant h it gives floor((n-1)/(1+h)). For recorded orders drawn
without replacement uniformly, all minors up to this size are estimable
as in S327 by taking any such set of intervals. The proof of S327 uses
the horizon at each selected position separately.

Suppose we have capacities b_1,...,b_R. Let q=min(n-1,p). Exactly the
following functions of the q squared singular values of centered Z can
be estimated without bias for all such nuisance laws: symmetric polynomials
whose nonzero monomial symmetric terms, with partition lambda, satisfy

      2 sum_{i<=l} lambda_i <= sum_r min(l,b_r), 1<=l<=q.         (A)

For e_k this reduces to sum min(k,b_r)>=2k. The trace power tr(G^k)
always needs 2k positive-capacity passes. Outside the models above the
bounds are not asserted. In particular a pass is not a collection of
independent noise vectors.

Necessity, allowing arbitrary estimators. Restrict to an adversarial
submodel with independent innovations given the orders. On bounded open
balls for Z and for every table entry of the nuisance means, use independent
simplex-product laws as in S324, separately for each order. These laws have the specified conditional means and allowed
innovations. We make no lower-bound claim for a narrower additive-noise
model excluding current-dependent centered innovations. Expected
values have a multiaffine expansion in
the ordered observation means. It is constant in all nuisance parameters.

At zero nuisance collect the terms using any given set D of positions.
If all identities at D are determined by the corresponding nuisance
keys together, the sum of terms using AT LEAST D is zero. Indeed differentiate
in those nuisance entries, one coordinate per selected slot. The derivative
is zero by unbiasedness and a term contributes exactly when its assignments
give these keys and it uses all those slots. Multiply by the corresponding
known Z entries at D, then sum over consistent keys and coordinates.
This recovers exactly that sum. A last interval touching n-1 gives such
a singleton. Intersecting intervals give such a pair: the earlier key
reveals the later assignment, the later key the earlier one. Every union
of these obstructions has the same determination property. Inclusion-
exclusion therefore removes all obstructed terms at once. The remaining
monomials use at most b_r distinct labels in pass r, proving a bound
sum_r min(l,b_r) on the total degree in any l label rows. Nested balls
give global polynomiality.

A centered spectral function restricts on diagonal signals in orthonormal
centered coordinates to an even symmetric polynomial in signed singular
values, hence a polynomial in their squares. To realize the maximal degree
in l labels, use the span of their centered coordinate vectors for the
first l orthonormal signal directions. This span has dimension l for
l<=n-1. Their changes can be made by modifying just those original rows.
Other directions stay fixed. A leading monomial symmetric term of maximum
weight on these l coordinates cannot be canceled identically by another
partition. This proves (A).

Sufficiency. For a partition lambda, products of elementary coefficients
with heights lambda' (the column lengths of the partition) have leading
monomial symmetric term lambda and other terms dominated by lambda
in all partial sums, by counting how many times the first l variables
can be used. Triangular elimination thus suffices. Cauchy-Binet expands
each product into products of minors with size list a consisting of
each of those heights twice. Allocate 2 lambda_i tokens from each row
i to distinct passes with capacities b_r. A unit-edge bipartite flow
exists exactly under (A) by max-flow min-cut: the worst l source rows
are the largest. If the resulting loads sorted are c, their first j
sum to at most sum_i min(j,2 lambda_i) = sum_{i<=j} a_i. Thus a
majorizes c. A finite sequence of unit transfers from a larger to a
smaller degree, followed by sorting, realizes these loads.

The needed determinant transfer does not require genericity. Consider
one p-minor and one s-minor with p>s, forming a square (p+s)-matrix
by concatenating their row lists and their column lists. Repeated
indices are allowed as formal copies. Let V_{I,J} denote the signed
product of complementary minors, equivalently the signed sum over
permutations sending I onto J. For fixed I of size p and T of size p-1,

  sum_{J containing T, |J|=p} V_{I,J}
    = sum_{L subset I, |L|=p-1} V_{L,T}.                          (B)

Both count permutations with inverse image of T contained in I. The
left incidence matrix D from p-sets to (p-1)-sets has full column rank:
D'D=(p-s)I+U'U for incidence U from p-sets to (p+1)-sets. Equal off-
diagonals count pairs differing by one exchange. Thus solve for any
product on the left in terms of products of sizes p-1 and s+1. Repeating
this and using one unbiased minor per fresh pass gives the result. This
uses classical determinant straightening, Boolean incidence and flow
arguments, not a claim that those ingredients are new.
"""
from itertools import combinations
from math import comb
import numpy as np
import networkx as nx

def schedule(h):
    h=tuple(h);n=len(h)
    if n<1 or any(v<0 or v!=int(v)for v in h):raise ValueError('invalid horizon')
    a=[];end=-1
    for u,j in sorted((j+v,j)for j,v in enumerate(h)if j+v<n-1):
        if j>end:a.append(j);end=u
    return a
def admissible(part,limits):
    if any(i<1 or i!=int(i)for i in part)or any(v<0 or v!=int(v)for v in limits):
        raise ValueError('nonnegative integer limits and positive integer parts')
    z=sorted(part,reverse=True)
    return all(2*sum(z[:j])<=sum(min(j,c)for c in limits)for j in range(1,len(z)+1))
def loads(part,limits):
    G=nx.DiGraph()
    for i,x in enumerate(part):
        G.add_edge('source',('part',i),capacity=int(2*x))
        for j,c in enumerate(limits):G.add_edge(('part',i),('pass',j),capacity=1)
    for j,c in enumerate(limits):G.add_edge(('pass',j),'sink',capacity=int(c))
    G.add_nodes_from(['source','sink'])
    f,q=nx.maximum_flow(G,'source','sink')
    if f!=2*sum(part):return None
    return [q['pass',j]['sink']for j in range(len(limits))]
def steps(part,limits):
    target=loads(part,limits)
    if target is None:raise ValueError('infeasible')
    a=[sum(t>=j for t in part) for j in range(1,max(part,default=0)+1)for _ in range(2)]
    a.extend([0]*(len(limits)-len(a)))
    b=sorted(target,reverse=True);out=[]
    while a!=b:
        i=next(i for i in range(len(a))if a[i]>b[i])
        j=next(j for j in range(i+1,len(a))if a[j]<b[j])
        assert a[i]>=a[j]+2
        out.append((a[i],a[j]))
        a[i]-=1;a[j]+=1;a.sort(reverse=True)
        assert (np.cumsum(a)>=np.cumsum(b)).all()
    return target,out
def incidence(n,k):
    a=list(combinations(range(n),k-1));h=list(combinations(range(n),k))
    return np.asarray([[int(set(v)<=set(w))for w in h]for v in a],int)
def sign(ix):
    return (-1)**(sum(ix)-len(ix)*(len(ix)-1)//2)
def complementary(Z,I,J):
    v=range(len(Z))
    a=[i for i in v if i not in I];b=[i for i in v if i not in J]
    return sign(I)*sign(J)*np.linalg.det(Z[np.ix_(I,J)])*np.linalg.det(Z[np.ix_(a,b)])
def transfer(Z,p):
    """Compute product of the top left and bottom right minor by smaller factors."""
    n=len(Z)
    if p*2<=n or p>n:raise ValueError('need larger first block')
    D=incidence(n,p)
    b=[sum(complementary(Z,L,T)for L in combinations(range(p),p-1))
       for T in combinations(range(n),p-1)]
    return np.linalg.lstsq(D,b,rcond=None)[0][0]

