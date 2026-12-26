"""S338. A finite criterion for every exposure pattern and shift design.

Law: one uniform permutation J with one-hot label columns. Means at time
t are z_{pi[t]} plus an arbitrary vector table indexed by assignments at
known positions K_t (not t), possibly with external randomness. Allow
conditionally mean-zero innovations as in S328. D is a fixed shift design,
invariance required pathwise. Aim: the kth compound of P Z. Only assume
1<=k<=min(n-1,p) and suitable moments.

Criterion. There exists ANY unbiased invariant rule iff there exists a
single chronological coefficient A giving

             C_k(J) A C_k(Y).

Require A=A C_k(P_D), with P_D the orthogonal projector off D.
We can require C_k(P) A=A, with P the centering projector. Calibrate
tr(C_k(P) A)=C(n-1,k). For every nonempty set B of s<=k nuisance
positions, let W_B insert e_B on the left of a (k-s)-wedge, and G_B
be the subgroup fixing each position in the union of K_t, t in B.
The remaining constraints are

        sum_{R in G_B} C_k(R) A W_B C_{k-s}(R)' = 0.             (1)

Indeed expand in independent table entries for nuisance contributions.
At a fixed set of consistent keys the other labels are uniformly permuted
on the unexposed positions. For canonical keys this is exactly (1);
all other keys follow by label renaming. Distinct inputs in each minor
suffice for conditionally centered innovations. With no nuisance the
permutation average commutes with all label permutations. On k-subsets
its entries vanish when two or more members differ on either side
(swap two such members). The diagonal and one-swap terms are each a
single signed orbit, so the commutant is spanned by I and C_k(P).
Centering the output and the trace condition therefore suffice.

Necessity and efficiency. Restrict to deterministic means and Gaussian
noise with separable covariance K, S. Whiten features, and take contrasts
E=H Y with H D=0, H K H'=I spanning the shift quotient. Invariance
retains exactly pi and E. For any proposed estimator of a minor on
columns 1..k, project it conditionally on pi at zero mean onto all kth
minors of these columns of E. They are orthogonal, each with squared
norm k!. The projection is itself unbiased for all allowed means.

To see this, take any n by k direct response and any nuisance tables.
Let F(pi) be the resulting n by k mean. Multiply the direct responses
and tables on the right by the same free k by k matrix L. Differentiate
the expectation by det(partial/partial L) at zero. The target derivative
is k! times the target at L=I. On the Gaussian likelihood it gives
det((H F)' E[:, :k]) by antisymmetry. Quadratic contractions vanish.
Cauchy-Binet yields precisely k! times the expectation of the projection
at L=I. Differentiation holds for finite null variance, or by Gaussian
domination for everywhere-integrable rules. All resulting coefficients
are finite. This proves necessity of a linear map on observed minors,
with possibly order-dependent coefficients. Symmetrizing over label
permutations gives the single coefficient A above. Project its output
on C_k(P) without changing expectation.

The minimum-variance solution at the Gaussian null minimizes the squared
Frobenius norm of A in whitened quotient coordinates. Indeed the full
minimum over order-dependent coefficients is unique and respects label
equivariance by symmetry. The unrestricted linear constraints separate
for each output entry; the minimum is orthogonal to every other solution's
difference entry by entry. The preceding score projection then gives
a Loewner bound among ALL unbiased rules for simultaneous entries.
Separate column sets are orthogonal after whitening, and unwhitening is
a fixed linear map. For actual risk within the chronological coefficient
class one may instead minimize tr(A M A') for M=E C_k(Y Y'), since the
risk subtracts the same ||C_k(PZ)||^2 from this second moment. This
statement needs no Gaussian assumption. Neither result says that an
empirical M is accurate or that a biased alternative cannot win.

Orbit implementation. For a row I and column R of size k and k-s in
(1), retain known indices and the number of shared unknowns. If either
side has two private unknowns, a transposition kills that orbit. Else
sum entries with signs from rearranging known, shared, and private
indices. Simultaneous permutations of the shared block have sign
squared one. This avoids constructing the n! assignments but the
coefficient dimension still grows quickly. Use small panels only.
"""
from itertools import combinations
from math import comb
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from scipy.linalg import lstsq
from scipy.sparse import csr_matrix,kron,eye
from guard_linear import design,metric
from forward_minor import basis
from sequential_minor import compound,order

@lru_cache(maxsize=4096)
def parity(seq):
    return 1-2*(sum(a>b for i,a in enumerate(seq)for b in seq[i+1:])%2)

def signed_constraints(K,k):
    n=len(K);sub=list(combinations(range(n),k));m=len(sub)
    idx={a:i for i,a in enumerate(sub)}
    I=[];J=[];V=[];count=0
    for s in range(1,k+1):
        for B in combinations(range(n),s):
            known=K[list(B)].any(0)
            orbits={}
            for rem in combinations([t for t in range(n)if t not in B],k-s):
                col=idx[tuple(sorted(B+rem))]
                w=parity(B+rem)
                fixed=tuple(j for j in rem if known[j])
                rest=set(rem)-set(fixed)
                for row,a in enumerate(sub):
                    loc=tuple(i for i in a if known[i])
                    unknown=set(a)-set(loc)
                    both=tuple(sorted(unknown&rest))
                    if len(unknown)-len(both)>1 or len(rest)-len(both)>1:continue
                    left=loc+both+tuple(unknown-rest)
                    right=fixed+both+tuple(rest-unknown)
                    key=(loc,fixed,len(both))
                    rank=orbits.setdefault(key,len(orbits))
                    I.append(count+rank);J.append(row*m+col)
                    V.append(w*parity(left)*parity(right))
            count+=len(orbits)
    return csr_matrix((np.asarray(V,float),(I,J)),shape=(count,m*m))

@dataclass(frozen=True)
class Rule:
    k:int
    A:np.ndarray
    information:float
    second:float
    rank:int
    equations:int
    def __call__(self,pi,Y):
        pi=order(pi)
        return compound(np.eye(len(pi))[:,pi],self.k)@self.A@compound(Y,self.k)
def fit(K,k,D=None,*,temporal=None,moment=None):
    K,D=design(K,D);n=len(K)
    if not 1<=k<n:raise ValueError('rank')
    if temporal is not None and moment is not None:raise ValueError('two metrics')
    H=basis(n,D,temporal).H
    if len(H)<k:return None
    m=comb(n,k);r=comb(n-1,k)
    L=compound(H,k)
    if moment is not None:
        M=metric(moment,m)
        L=np.linalg.solve(np.linalg.cholesky(L@M@L.T),L)
    C=signed_constraints(K,k)
    F=C@kron(eye(m),csr_matrix(L.T),format='csr')
    P=compound(np.eye(n)-1/n,k)
    t=(P@L.T).ravel()
    # Projection in whitened compound coordinates, Euclidean inner product.
    co,_,rank,_=lstsq(F.T.toarray(),t,cond=1.e-11,lapack_driver='gelsy')
    u=t-F.T@co
    if np.linalg.norm(u)<=1.e-9*max(np.linalg.norm(t),1.e-30):return None
    info=u@u
    A=(u.reshape(m,-1)@L)*r/info
    np.testing.assert_allclose(P@A,A,atol=3.e-8,rtol=2.e-8)
    np.testing.assert_allclose((P*A).sum(),r,atol=2.e-8)
    np.testing.assert_allclose(C@A.ravel(),0,atol=3.e-8)
    return Rule(k,A,info,r*r/info,rank,F.shape[0])
