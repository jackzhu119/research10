"""S289. Recoverability of hidden assignments without recorded responses.

Let K blocks be matched one to one to K symbols. There are K r positions
per block. Each assigned symbol must occur r times in its block. This is
the ONLY assumption needed to build the bipartite graph G with an edge
at each count r. Every feasible answer is a perfect matching. Conversely
every matching meets those constraints. The number is the permanent.

Conditional law: suppose a priori all assignments are equally probable.
In each block place the r designated stimuli uniformly and fill the
remainder with independent uniform draws from the OTHER K-1 symbols.
Then any particular displayed word has probability
    1 / (choose(Kr,r) (K-1)^((K-1)r))
for each allowed edge, zero otherwise. Thus the posterior is uniform
on matchings. More generally this holds for any likelihood constant
on matchings, including multiplicative row/column factors on allowed
edges (one factor of each type per matching). If every allowed edge
lies on some perfect matching and edge likelihoods are positive,
these factors are also necessary: a vector of log edge weights constant
on all matchings is orthogonal to differences of doubly stochastic
points on this support. Their barycenter is positive on every allowed
edge so those differences span all perturbations of zero row and column
sums (Birkhoff-von Neumann). The orthogonal complement is exactly the
row/column span. Edges on no matching never enter the likelihood.

This says when the uniform-matching posterior is valid, not when it
contains no information. For the latter, assuming full prior support,
the graph must be complete for every possible realization AND every
realization must be equally likely under each assignment. Balancing
all letters ensures the graph condition, but a hidden rule putting
the target first can leak everything despite equal counts.

For a prefix length t of the current block with c appearances of a
proposed target, multiply all still-possible assignment weights by
  choose(Kr-t,r-c)(K-1)^c
(dropping factors independent of c). Earlier display words are fully
observed, all later rows are invisible. At t=Kr this reduces to the
count filter. Such prefixes disclose no responses or target labels.

Relabel by the true matching, so each row i has its diagonal plus
a random subset of off-diagonal edges. An alternative matching is a
collection of vertex-disjoint directed cycles on those edges. A single
target is forced iff its vertex is on no directed cycle. By inclusion-
exclusion over nonempty subsets of sinks, with u_0=1:
  u_n = sum_{j=1}^n (-1)^(j+1) choose(n,j) b(n-1)^j u_{n-j}.
Here u_n is the probability that an induced n-vertex graph is acyclic
and b(s) is the probability a row has no edges to s specified other
vertices. Each DAG has a sink and removing sinks cannot remove a cycle.
For arbitrary row dependence within a row we only need that rows are
independent and arcs to other vertices exchangeable. Do NOT exponentiate
the probability of a missing edge to calculate b.

Expected number of matchings: sum over support size of an alternative
permutation. Every moved vertex demands precisely one off-diagonal edge
so only marginal p=P(edge) is needed, not rowwise independence of arcs.
For K>=3 fixed, p is a binomial mass at its mean, asymptotically
sqrt((K-1)/(2 pi (K-2) r)). Nonuniqueness requires at least two moves,
and the transpositions give probability choose(K,2) p^2+O_K(p^3)
by inclusion-exclusion (intersections require at least three rows).
For K=2 both counts are always r. For variable K, if Kp<1, a cycle
union bound gives P(nonunique) <= -log(1-Kp)-Kp. Longer blocks with
the same fixed target fraction can make hiding the instruction harder.
"""
from functools import lru_cache
from fractions import Fraction as F
from math import comb,factorial,log2
from itertools import permutations,product
import numpy as np

@lru_cache(maxsize=None)
def included(K,r,j):
    """Probability j specific other letters each occur exactly r times."""
    q=K-1
    if r<1 or not 0<=j<=q or K<2:raise ValueError
    n=q*r
    return F(factorial(n)*(q-j)**(n-j*r),
             factorial(n-j*r)*factorial(r)**j*q**n)

@lru_cache(maxsize=None)
def exclude(K,r,s,already=0):
    """Joint probability for some fixed inclusions, and s other exclusions."""
    return sum((-1)**j*comb(s,j)*included(K,r,already+j) for j in range(s+1))

def row_pmf(K,r):
    mass=[exclude(K,r,K-1-j,j)for j in range(K)]
    assert min(mass)>=0 and sum(v*comb(K-1,j)for j,v in enumerate(mass))==1
    return mass

def analytic(K,r):
    u=[F(1)]
    for n in range(1,K+1):
        b=exclude(K,r,n-1)
        u.append(sum((-1)**(j+1)*comb(n,j)*b**j*u[n-j]for j in range(1,n+1)))
    der=[1,0]
    for i in range(2,K+1):der.append((i-1)*(der[i-1]+der[i-2]))
    p=included(K,r,1)
    mean=sum(comb(K,j)*der[j]*p**j for j in range(K+1))
    return p,u[-1],mean

def graph_law(K,r):
    if K>5:raise ValueError('enumeration up to 5 letters')
    p,u,mean=analytic(K,r)
    perms=np.array(list(permutations(range(K))))
    n=len(perms)
    onehot=np.eye(K,dtype='f4')[perms].reshape(n,-1)
    digits=np.array(list(product((0,1),repeat=K-1)),dtype=int)
    allowed=np.stack([np.insert(digits,j,1,axis=1)[:,perms[:,j]]for j in range(K)]).astype(bool)
    pmf=np.array([float(c)for c in row_pmf(K,r)])[digits.sum(1)]
    count=len(pmf)**K;totals=np.zeros(8)
    law=np.zeros(n+1);b=len(pmf)
    for i in range(0,count,8192):
        keys=(np.arange(i,min(i+8192,count))[:,None]//(b**np.arange(K)))%b
        prob=pmf[keys].prod(1)
        possible=allowed[np.arange(K),keys].all(1)
        num=possible.sum(1)
        assert num.min()>0
        votes=(possible.astype('f4')@onehot).reshape(-1,K,K)
        best=votes.max(2)
        top=(votes==best[:,:,None])
        force=(best==num[:,None]).sum(1)
        # Identity assignment after relabelling. Conditional Bayes accuracy
        # averaged over all observations equals tie-credit under this truth.
        actual=(np.diagonal(top,axis1=1,axis2=2)/top.sum(2)).mean(1)
        row_only=(1/(1+digits.sum(1)[keys])).mean(1)
        totals+=np.stack((num,num==1,force,1/num,best.mean(1,dtype=float)/num,actual,row_only,np.log2(n/num)))@prob
        law+=np.bincount(num,weights=prob,minlength=n+1)
    np.testing.assert_allclose(totals[:2],[float(mean),float(u)],atol=1.e-11)
    np.testing.assert_allclose(totals[4],totals[5],atol=1.e-11)
    np.testing.assert_allclose(law.sum(),1.,atol=1.e-11)
    keys=('expected','unique','forced','exact','marginal','tie','row_only','bits')
    return dict(K=K,r=r,patterns=count,p=float(p),**dict(zip(keys,totals))),law

def prefix_weight(K,r,counts):
    t=sum(counts)
    return np.array([comb(K*r-t,r-int(c))*(K-1)**int(c)if c<=r and r-c<=K*r-t else 0
                     for c in counts],dtype=object)

def posterior(prefix,K,r,perms):
    n=K*r;prior=np.ones(len(perms),dtype=object)
    for j,b in enumerate(range(0,len(prefix),n)):
        m=np.bincount(prefix[b:b+n],minlength=K)
        if len(prefix)-b>=n:prior*=m[perms[:,j]]==r
        else:prior*=prefix_weight(K,r,m)[perms[:,j]]
    if not prior.any():raise ValueError('no feasible assignment')
    return prior
