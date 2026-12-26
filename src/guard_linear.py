"""S335. Minimize actual design risk without reference responses.

A fresh uniform random order has one-hot label columns J. The direct
response Z is fixed. At each t, the mean nuisance is an arbitrary
function of labels at known positions K_t, excluding t. Centered
innovations are allowed. For now known may be ANY deterministic
boolean matrix with zero diagonal, including non-chronological masks.
A proposed estimator J G Y is equivariant to label renaming, linear
with a common operator on each feature, and is exactly invariant to
the shift Y -> Y + D A for each realization.

The necessary and sufficient conditions for universal unbiasedness
for P Z and this invariance are

    1' G = 0,  G[s,t] = 0 for s in K_t,  tr(G)=n-1,  G D=0.

Proof. Choose nuisance only at one time and one key. Every observed
label s in that key requires G[s,t]=0, the other labels are exchangeable
and require the column to sum to zero. These conditions remove all
nuisances. E[J G J'] is a scalar times P by permutation symmetry and
the trace gives its scalar. Finally J is invertible.

Let M=E[Y Y'] be positive definite. The *actual* Frobenius risk of any
such G is tr(G M G') - ||P Z||^2. No independence of disturbances or
Gaussian law is used for this equality. Minimize the first quantity.
For output time s, let Q_s have columns spanning the kernel of D'
supported on {t: s is not in K_t}. Write B_s=Q_s(Q_s'M Q_s)^(-1)Q_s'.
The projection of the trace functional has row s equal to
[B_s(e_s-lambda)]' where (sum B_s)lambda=sum B_s e_s. The linear
system is consistent by orthogonality to its common nullspace.
The projected trace is the squared M norm of this matrix; normalize
its trace to n-1. Indeed its M inner product against every feasible
matrix equals that matrix's trace, by the row and column constraints.
Cauchy-Schwarz gives optimality and uniqueness. No distributional
claim is made about replacing M by training moments. An independently
trained G still satisfies unbiasedness on fresh draws.

At the Gaussian null with temporal covariance K proportional to M,
this also minimizes covariance for every entry among all measurable
unbiased shift-invariant rules. Here is a contrast-level proof. Let R be the trace representer
before scaling with the actual M (R=G*information/(n-1)).
Row projection gives e_s-M R[s,:]'=lambda + D b_s + u_s where u_s
is supported on times t with s in K_t. Therefore for any centered
label contrast z, M R' J' z equals J' z plus nuisance terms at every
time t and an order-specific shift in D. The lambda part cancels.
This is an allowed least favorable mean path modulo exact invariance.
Under matrix-normal noise with row covariance M and feature covariance
S, mean perturbation (M R' J' z)(S w)' has score z' J R Y w.
Differentiate the expectation difference of any two universally
unbiased invariant estimators on this path. It vanishes, so their
difference is orthogonal to every estimate entry. This gives the
Loewner bound and uniqueness up to null sets. If R=0, the same
decomposition hides every centered direct response as nuisance plus
shift, even with no noise, ruling out any unbiased estimator.
Equality at a Gaussian null and actual risk optimality in the stated
linear class are separate results. Neither implies dominance over
biased methods or over learned nonlinear predictors at nonzero signal.
"""
import numpy as np
from scipy.linalg import null_space
from dataclasses import dataclass
from sequential_minor import order

def visibility(end):
    end=np.asarray(end)
    n=len(end);t=np.arange(n)
    if end.shape!=(n,)or end.dtype.kind not in 'iu'or np.any(end<t):
        raise ValueError('end must be at or after this slot')
    return (t[None,:]<=end[:,None])&~np.eye(n,dtype=bool)
def guard(n,h):
    return visibility(np.arange(n)+h)
def design(known,D):
    k=np.asarray(known);n=len(k)
    if k.shape!=(n,n)or k.dtype!=bool or np.diag(k).any():raise ValueError('mask')
    d=np.asarray(D,float)if D is not None else np.empty((n,0))
    if d.ndim!=2 or len(d)!=n or not np.isfinite(d).all():raise ValueError('design')
    return k,d
def verify(G,k,D):
    n=len(G)
    np.testing.assert_allclose(G.sum(0),0.,atol=1.e-8)
    np.testing.assert_allclose(G[k.T],0.,atol=1.e-8)
    np.testing.assert_allclose(np.trace(G),n-1,rtol=1.e-9)
    np.testing.assert_allclose(G@D,0.,atol=1.e-8*max(1.,np.linalg.norm(D)))
@dataclass(frozen=True)
class Operator:
    G:np.ndarray
    information:float
    second:float
    def __call__(self,pi,Y):
        return (self.G@Y)[order(pi).argsort()]

def metric(M,n):
    M=np.asarray(M,dtype=float)
    if M.shape!=(n,n)or not np.isfinite(M).all():raise ValueError('metric')
    if not np.allclose(M,M.T,rtol=1.e-10,atol=1.e-12):raise ValueError('symmetric')
    np.linalg.cholesky(M)
    return M

def project(known,M,D=None):
    k,d=design(known,D);n=len(k)
    if n<2:raise ValueError('panel')
    M=metric(M,n)
    scale=np.trace(M)/n
    m=M/scale
    S=np.zeros((n,n));u=np.zeros(n);blocks=[]
    for s in range(n):
        free=np.flatnonzero(~k[:,s])
        T=np.ix_(free,free)
        V=null_space(d[free].T)if d.shape[1]else np.eye(len(free))
        C=V.T@m[T]@V
        B=V@np.linalg.solve(C,V.T)
        j=free.searchsorted(s)
        S[T]+=B;u[free]+=B[:,j];blocks.append((free,B,j))
    lam=np.linalg.lstsq(S,u,rcond=None)[0]
    R=np.zeros((n,n))
    for s,(f,B,j)in enumerate(blocks):
        R[s,f]=B[:,j]-B@lam[f]
    a=np.trace(R)
    if a<=1.e-11:
        if np.linalg.norm(R)>1.e-7:raise ArithmeticError('ill-conditioned projection')
        raise ValueError('no nonzero trace')
    np.testing.assert_allclose(np.sum((R@m)*R),a,rtol=2.e-9,atol=1.e-10)
    G=R*((n-1)/a);verify(G,k,d)
    return Operator(G,a/scale,(n-1)**2*scale/a)

def gram(Y):
    if Y.ndim!=3:raise ValueError('orders, positions, features')
    return np.einsum('bip,bjp->ij',Y,Y,optimize=True)/len(Y)
