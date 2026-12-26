"""S298. Distribution-free estimation of a function of a common centre.

Fix n>=1 vector observations X_i = z + E_i. Assume only independent
errors with E_i equal in law to -E_i, with arbitrary dependence inside
each vector. For the characterization require unbiasedness for *all*
finitely supported laws of this kind. For construction finite absolute
moments of the degree used suffice. No invariance assumption on f.

Theorem. For measurable real f on R^p a universally unbiased estimator
exists exactly for polynomials of total degree <2^n. The answer stays
the same if the errors are required to be identically distributed.

Necessity. Symmetrize the estimator in its inputs. An expectation under
an iid mixture of n symmetric laws with the same centre is a homogeneous
degree n polynomial in the mixing probabilities. It must equal f(z)
times (sum probabilities)^n by homogeneity. The mixed coefficient shows
unbiasedness under independent draws, one from each component.
In particular with sign errors of arbitrary vector sizes h_i,
  2^n f(z) = sum_{s in {-1,1}^n} T(z+s_1 h_1,...,z+s_n h_n).
For each s apply the forward difference shifting z by a_s and h_i by
-s_i a_s. All differences commute. Their product kills the right side,
since each term has an annihilating factor. The left is the arbitrary
mixed difference of f of order 2^n, hence zero. The measurable version
of Frechet's polynomial equation yields the result. In particular, for
a polynomial target it suffices to take equal increments on a line of
nonzero leading coefficient. This direction never requires estimator
smoothness, or even estimator integrability beyond the finite supports.

Sufficiency. Evaluate f at linear combinations with weights w summing
to one. For degree d, the expectation as a function of w is f(z) plus
a linear combination of monomials w^a with every a_i even and
0<sum(a)<=d. This follows by expansion and central symmetry. It also
holds for a jointly sign-flip-invariant error vector without independence.
On the hyperplane sum w=1 the constant 1 cannot be in the span of those
monomials when d<2^n. Otherwise subtract the combination from 1 to get
an even-in-each-variable polynomial with constant term one, vanishing on
each of the 2^n different hyperplanes s.w=1 by changing signs. All their
distinct linear factors divide it, impossible by degree. Conversely the
product of those factors realizes this obstruction at exactly 2^n.
Thus a signed combination of evaluations cancels every nuisance term
and preserves the constant. Nonnegative input weights suffice, by
restriction to a simplex with relative interior. A finite explicit grid
is the degree m simplex lattice with m largest even <=d, since evaluation
there is unisolvent on the hyperplane up to degree m (use products of
falling factorials of m*w_i with total order m as cardinal polynomials).
Average over permutations to reduce the dimension. Mixture coefficients
can and generally must be negative. No variance guarantee follows.

Without symmetry, arbitrary iid two-point laws on each line force
degree at most n by the binomial expansion. For a degree <=n polynomial
use ordinary independent multilinear factors for each monomial. Thus
this symmetry result and the usual iid cutoff pose different problems.
"""
from fractions import Fraction
from itertools import permutations,product
from functools import lru_cache
from math import prod
import numpy as np

def partitions(total,n,cap=None):
    """Weakly decreasing n-tuples with given sum."""
    if cap is None:cap=total
    if n==1:
        if total<=cap:yield (total,)
        return
    for i in range(min(cap,total),(total+n-1)//n-1,-1):
        for a in partitions(total-i,n-1,i):yield (i,)+a

@lru_cache(None)
def orbit(v):
    return tuple(sorted(set(permutations(v))))

def even_indices(n,d):
    return tuple(tuple(2*j for j in a)for t in range(d//2+1)for a in partitions(t,n))

def table(n,d):
    import sympy as sy
    m=max(1,d//2*2)
    nodes=list(partitions(m,n))
    alpha=even_indices(n,d)
    # Unnormalized integer rows. Only the constant row has nonzero RHS.
    V=sy.Matrix([[sum(prod(i**j for i,j in zip(b,a))for b in orbit(w))for w in nodes]for a in alpha])
    return m,nodes,V,sy.eye(len(alpha))[:,0]

@lru_cache(None)
def design(n,d):
    """Return (integer denominator, tuples of node and per-node weight).

    Exact rational construction, not designed for large n.
    """
    if not(isinstance(n,int)and n>0 and isinstance(d,int)and d>=0):raise ValueError('n,d')
    if d>=2**n:raise ValueError('insufficient symmetric samples')
    m,nodes,V,b=table(n,d)
    x,p=V.gauss_jordan_solve(b)
    x=x.subs(dict.fromkeys(p,0))
    assert V@x==b
    return m,tuple((v,Fraction(int(a.p),int(a.q)))for v,a in zip(nodes,x)if a!=0)

def expanded(n,d):
    m,r=design(n,d)
    return [(tuple(Fraction(i,m)for i in q),a)for w,a in r for q in orbit(w)]

def evaluate(fn,views,d):
    """fn is a polynomial of degree <=d, first axis indexes views."""
    x=np.asarray(views,float)
    vals=expanded(len(x),d)
    return sum(float(a)*fn(np.tensordot(np.asarray(w,float),x,axes=(0,0)))for w,a in vals)

def mixed_difference(fn,z,steps):
    """Forward mixed difference diagnostic. Avoid high orders on floats."""
    vals=[fn(z+sum(h*r for h,r in zip(steps,u)))*(-1)**(len(u)-sum(u))
          for u in product((0,1),repeat=len(steps))]
    return sum(vals)
