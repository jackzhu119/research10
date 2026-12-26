"""S354. Uniform randomization under structural support constraints.

Specialize S351 to two displays from m cycles of d symbols, s=2d
allowed displays per cycle. Distinguish starting position in all counts.
For uniform exposure and equal-magnitude full-contrast weights, each
ordered pair of different cycles must contribute a constant integer
number B_ij of each of its s^2 transitions. The zero-diagonal matrix B
has equal row and column sums r, and is connected after ignoring edge
directions. These conditions suffice by the Euler tour theorem applied
to A = B kron ones(s,s). N=m*r*s^2. The k=2 result in S351 follows by
r>=1. Here temporal predictability and erasure risk both depend on B.

For erasures of windows independently with probability e, an ordered
product with multiplicity b>0 survives with probability (1-e^b)^(s^2).
Condition on retention of a random window: the probability it belongs
to a surviving product is sum b*(1-e^b)^(s^2-1)/(mr). This measures
whether a record can contribute, not the precision of unequal weights.
Both criteria favor concentration at one successor cycle per row.
Indeed combine all products in a row into the same s^2 cell bins,
identifying local indices by a fixed bijection. Any surviving product
before combining still survives after combining. A directed cycle with
multiplicity r realizes this optimum and maximizes the informative
fraction. Worst-case resistance to arbitrary window deletions is mr
for ALL these schedules. These claims do not model missing people,
serial errors, raw display loss or outcome-dependent missingness.

Conditional entropy given a single previous cycle is the average
entropy of each normalized row. A uniform random start suffices. It is
maximized when counts in each row differ by at most one: moving one
unit from a larger to a smaller count improves entropy if the gap is at
least two. The same construction minimizes the largest next-cycle
probability. More generally any allowable row profile can be realized
identically by circulant shifts, assigning positive count to the first
cyclic distance. Thus maximization of ANY row-additive criterion under
the same per-row restrictions reduces to an integer partition of r
into at most m-1 parts. This includes the informative fraction under a
ceiling on each transition probability. It also includes any weighted
sum of one-step entropy, informative fraction and log failure
probability, with the ordinary precautions for zero or one probability.

Full-path entropy is distinct. With fixed B and initial display root,
the number of equally weighted chronological sequences is
    tree_root(A) * (rs) * ((rs-1)!)^(m*s) / prod_ij (B_ij!)^(s*s).
Here tree_root(A) counts directed spanning trees toward the root
including parallel-edge choices. This is the classical last-exit/ BEST
theorem divided by permutations of repeated transitions. The last exits
at all nonroots must form a tree, and each such tree with arbitrary
orderings of all other outgoing edges yields a complete tour. A walk
can get stuck only at the root. Unused outgoing edges would yield a
balanced unused graph, hence a chain of unused last exits reaching
the root, a contradiction. For open trails use the terminal vertex
as root and ignore isolated unused vertices. Sampler uses Wilson's
loop-erased walks on directed edges weighted by multiplicity then
reserves the last exit of every nonroot. It samples labeled tours
uniformly, hence their equal-multiplicity display projections uniformly.

The directed tree theorem gives
  tree_root(A)=tree_0(B) s^(m-2) (rs)^(m(s-1)).
The Laplacian acts as s times the macro Laplacian on constant blocks
and rs times identity on the within-block zero-sum space. Multiply
nonzero eigenvalues and divide by ms (equal tree counts by balance).
For m=3 the only possibilities are clockwise a and anticlockwise r-a
for all rows. The macro tree count is r^2-a(r-a). Moving toward
balance from a<floor(r/2) changes the factorial factor by
((r-a)/(a+1))^(3*s^2), more than offsetting the drop in tree count:
the fractional tree loss relative to the new count is at most
(r-2a-1)/(a+1) by the tree formula. Thus near balance maximizes both
entropies in this case. None of these results promise fresh independent
assignments to a decoder that has seen the entire prefix.
"""
from itertools import product
from collections import Counter
from math import prod,factorial,log2
import random
import numpy as np

def matrix(M):
    a=np.asarray(M)
    if (a.ndim!=2 or a.shape[0]!=a.shape[1]or not len(a)or
        a.dtype.kind not in 'iu'or (a<0).any()):raise ValueError('counts')
    return a.astype(np.int64)

def determinant(a):
    # Integer fraction-free elimination, including singular cases.
    x=[list(map(int,q))for q in a]
    n=len(x);prev=sgn=1
    if not n:return 1
    for i in range(n-1):
        if not x[i][i]:
            j=next((l for l in range(i+1,n)if x[l][i]),None)
            if j is None:return 0
            x[i],x[j]=x[j],x[i];sgn=-sgn
        q=x[i][i]
        for j in range(i+1,n):
            for k in range(i+1,n):
                v=x[j][k]*q-x[j][i]*x[i][k]
                x[j][k],rem=divmod(v,prev)
                if rem:raise ArithmeticError('nonexact division')
        prev=q
    return sgn*x[-1][-1]
def trees(M,root=0):
    a=matrix(M)
    if not 0<=root<len(a):raise ValueError('root')
    f=np.arange(len(a))!=root
    return determinant((np.diag(a.sum(1))-a)[np.ix_(f,f)])
def trails(M,start,end):
    a=matrix(M);d=a.sum(1);delta=d-a.sum(0)
    if not(0<=start<len(a)and 0<=end<len(a)):raise ValueError('endpoints')
    b=np.zeros(len(a),int);b[start]+=1;b[end]-=1
    if not np.array_equal(b,delta):return 0
    active=(d+a.sum(0)>0);active[end]=True
    ix=np.flatnonzero(active)
    arbs=trees(a[np.ix_(ix,ix)],int(np.sum(ix<end)))
    if not arbs:return 0
    n=arbs*prod(factorial(int(d[v])-1+int(v==end))for v in ix)
    c=prod(factorial(int(u))for u in a.flat)
    result,rem=divmod(n,c)
    assert not rem
    return result
def law(M,start,end):
    a=matrix(M);out=[0]*len(a)
    for v in np.flatnonzero(a[start]):
        a[start,v]-=1
        out[v]=trails(a,v,end)
        a[start,v]+=1
    return out
def valid(B):
    a=matrix(B);m=len(a);r=int(a[0].sum())
    if m<2 or np.any(np.diag(a))or not r or np.any(a.sum(1)!=r)or np.any(a.sum(0)!=r)or not trees(a):
        raise ValueError('no balanced connected schedule')
    return m,r
def circulant(m,parts):
    if m<2 or not len(parts) or len(parts)>=m or min(parts)<1:raise ValueError('parts')
    row=[0,*parts,*[0]*(m-1-len(parts))]
    a=np.array([np.roll(row,j)for j in range(m)])
    valid(a)
    return a
def partitions(r,k,upper=None):
    if not r:yield ();return
    if not k:return
    for u in range(min(r,upper or r),0,-1):
        for v in partitions(r-u,k-1,u):yield (u,*v)
def display_counts(B,s):
    valid(B)
    return np.kron(B,np.ones((s,s),int))
def count(B,s):
    m,r=valid(B)
    if not isinstance(s,int)or s<1:raise ValueError('s')
    tree=trees(B)*s**(m-2)*(r*s)**(m*(s-1))
    numerator=tree*(r*s)*factorial(r*s-1)**(m*s)
    denominator=prod(factorial(int(q))**(s*s)for q in np.asarray(B).flat)
    c,rem=divmod(numerator,denominator)
    assert c>0 and not rem
    return c
def metrics(B,s,e):
    if not 0<=e<=1:raise ValueError('erasure')
    m,r=valid(B)
    b=np.asarray(B);u=b[b>0].astype(float)
    t=(1-e**u)
    N=m*r*s*s
    return dict(m=m,s=s,r=r,total=N,entropy_macro=-sum(u/r*np.log2(u/r))/m,
                phase_guess=b.max(1).mean()/r,display_guess=b.max(1).mean()/r/s,
                path_bits=log2(count(B,s))/N,informative=np.sum(u*t**(s*s-1))/(m*r),
                probability=1-np.prod(1.-t**(s*s)),min_losses=m*r)
def uniform(A,root=0,seed=0):
    a=matrix(A);m=len(a);g=random.Random(seed)
    if not np.array_equal(a.sum(1),a.sum(0))or not trees(a,root):
        raise ValueError('balanced connected directed multigraph')
    adj=[[v for v,c in enumerate(q)for _ in range(c)]for q in a.tolist()]
    # Loop-erased walks to the tree. The final arrows on a walk erase
    # every loop, including loops through the starting point.
    parent={};reached={root}
    for v in range(m):
        if v in reached:continue
        j=v
        while j not in reached:
            k=g.choice(adj[j]);parent[j]=k;j=k
        j=v
        while j not in reached:reached.add(j);j=parent[j]
    for v,arcs in enumerate(adj):
        if v!=root:arcs.remove(parent[v])
        g.shuffle(arcs)
        if v!=root:arcs.insert(0,parent[v])
    x=[root]
    while adj[x[-1]]:x.append(adj[x[-1]].pop())
    assert x[-1]==root and len(x)==int(a.sum())+1
    return np.array(x)
