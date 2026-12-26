"""S287. A common response direction without command labels.

Consider one matched difference X with rows indexed by the repeated design.

    X = H B + alpha d h' + N

H contains known nuisance columns (e.g., group indicators). B is unrestricted.
M is the orthogonal projector off H. d is any member of a given dictionary,
possibly unknown or unobserved. h is the feature response we want to learn.
For a nonzero M d write u = M d / ||M d||. Noise after projection has mean
zero conditional on d, alpha. For any pair of feature columns a,b require
the symmetrized temporal cross moment of M N_a, M N_b to lie in a specified
linear space L. Our default L is the projection by M on both sides of
arbitrary diagonal matrices and symmetric constant-lag matrices. This allows
an entirely different covariance for each row, and an arbitrary symmetrized
feature covariance for each nonzero lag. It is not arbitrary colored noise:
off-diagonal moments varying with position within a lag can violate it.

Let W(u) be the orthogonal residual of uu' off L. Seek a symmetric matrix A
on the range of M, orthogonal to L with Frobenius norm <= 1. Then

    E[X' A X | d, alpha] = alpha^2 ||M d||^2 <A,W(u)> h h'.

A direction with strictly positive coefficient for EVERY possible nonzero
contrast exists iff 0 is outside the convex hull of the W. More precisely,
let W* be the point of that hull nearest zero. Any such A has minimum inner
product no larger than <A,W*> <= ||W*||. If W* != 0, project the origin
onto the segment from W* to each W. The one-sided derivative at W* gives
<W*,W-W*> >= 0. Thus A = W*/||W*|| achieves the bound. If W*=0 take A=0.
An arbitrary feasible A and a distribution on the candidate rays give lower
and upper certificates by evaluating their worst response and mixture norm.
No need for a probability law over the true commands or a unique optimizer
in the simplex. Uniform scaling of A across records is not necessary for
identification. A zero contrast contributes no signal.

There is a matching obstruction, stronger than a shortcoming of the estimator
for the following broad model. Suppose both orientations are permitted, null
noise has unrestricted law subject only to the stated first and second
moments, and latent amplitude may vary. If W*=0 choose a mixture yielding
zero, orient each sampled u by a fair sign, absorb the H part into B and
take alpha=1/||M d||. With N=0 the projected alternative is a random signed
u times h'. It is itself admissible null noise because its covariance in
time belongs to L for every feature pair. The raw H component can be zero
under both laws. No statistic then distinguishes these two distributions.
This does not address priors on sign, shared assignments between units,
parametric noise, known amplitudes or higher-order restrictions. Outside
this obstruction an expectation is identified up to scale and global sign,
not a guarantee of small estimation error, a neural origin or named targets.

This combines standard quadratic variance-component moments and convex
separation. Report numerical margins rather than asserting exact separation
on floating-point tests near zero.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import scipy.linalg as la
from scipy import sparse

@dataclass
class Certificate:
    kernel:np.ndarray
    mixture:np.ndarray
    lo:float
    hi:float
    pooled:np.ndarray
    pooled_lo:float
    plain:np.ndarray
    plain_lo:float
    rank:int
    err:float
    @property
    def gap(self):return self.hi-self.lo

def center(groups):
    _,j=np.unique(groups,return_inverse=True)
    H=np.eye(j.max()+1)[j]
    return np.eye(len(j))-(H/H.sum(0))@H.T

def nuisance_orth(M,lag=True):
    """An orthonormal basis for projected diagonal and optionally lag effects."""
    n=len(M)
    d=np.einsum('ij,ik->ijk',M,M)
    if lag:
        blocks=[]
        for i in range(1,n):
            b=M[:-i].T@M[i:]
            blocks.append(b+b.T)
        d=np.concatenate((d,np.array(blocks)))
    # Use the singular values of the basis itself. A Gram eigensolve
    # here could amplify spurious near dependencies.
    return la.orth(d.reshape(len(d),-1).T,rcond=1.e-11)

def mix(G):
    """Solve a minimum norm point problem on the probability simplex.

    Use equality subproblems, and check their full KKT conditions. Fall back to
    a convex solver for singular systems or active-set cycles. The returned simplex point is certified independently
    of the method. No solution quality is inferred from solver status alone.
    """
    n=len(G)
    if n==1:return np.ones(1)
    live=np.arange(n)
    seen=set()
    for _ in range(2*n):
        if not len(live)or tuple(live)in seen:break
        seen.add(tuple(live))
        try:
            R=la.cho_factor(G[np.ix_(live,live)],lower=True)
            v=la.cho_solve(R,np.ones(len(live)))
        except la.LinAlgError:break
        if not np.isfinite(v).all()or v.sum()<=0:break
        if v.min()<0:
            live=live[v>0];continue
        p=np.zeros(n);p[live]=v/v.sum()
        values=G@p
        if values.min()>=(p@values)-1.e-13:return p
        live=np.union1d(live,np.flatnonzero(values<(p@values)-1.e-13))
    import clarabel
    P=sparse.csc_matrix(np.triu(G));c=np.zeros(n)
    mat=sparse.vstack((np.ones((1,n)),-sparse.eye(n)),format='csc')
    b=np.r_[1.,np.zeros(n)]
    cones=[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(n)]
    opt=clarabel.DefaultSettings()
    opt.verbose=False
    opt.max_iter=250
    opt.tol_gap_abs=opt.tol_gap_rel=opt.tol_feas=1.e-11
    sol=clarabel.DefaultSolver(P,c,mat,b,cones,opt).solve()
    p=np.maximum(np.array(sol.x),0.)
    if p.sum()<=0 or not np.isfinite(p).all():raise ArithmeticError('no dual certificate')
    return p/p.sum()

def unit(x):
    norm=la.norm(x)
    return x/norm if norm>1.e-12 else np.zeros_like(x)

def feasible_error(A,M,lag=True):
    return max(float(np.max(np.abs(A-M@A@M))),float(np.max(abs(A-A.T))),
        float(np.max(abs(A.diagonal()))),max(0.,la.norm(A)-1),
        max([0.]+[abs(A.trace(i))for i in range(1,len(A))if lag]))

@lru_cache(maxsize=4)
def geometry(groups,lag=True):
    M=center(groups)
    return M,nuisance_orth(M,lag)

def certificate(v,groups,lag=True):
    """Candidate contrasts by observations. Empty signal set -> zero kernel."""
    v=np.asarray(v,dtype=float);groups=np.asarray(groups)
    if (v.ndim!=2 or groups.ndim!=1 or v.shape[1]!=len(groups)or len(groups)<2
       or not np.isfinite(v).all()):raise ValueError('invalid contrasts')
    M,Q=geometry(tuple(groups.tolist()),lag)
    u=v@M
    u=u[la.norm(u,axis=1)>1.e-11]
    n=len(groups)
    if not len(u):
        a=np.zeros_like(M)
        return Certificate(a,np.array([]),0.,0.,a,0.,a,0.,Q.shape[1],0.)
    u/=la.norm(u,axis=1,keepdims=True)
    T=np.einsum('ri,rj->rij',u,u).reshape(len(u),n*n)
    W=T-(T@Q)@Q.T
    G=W@W.T
    p=mix(G)
    assert p.min()>=0 and abs(p.sum()-1)<1.e-10
    w=p@W
    A=unit(w).reshape(n,n)
    # The exact zero matrix is always a feasible lower certificate. Near
    # numerical degeneracy report the resulting interval including zero.
    if la.norm(w)<1.e-7 and (feasible_error(A,M,lag)>1.e-9 or (T@A.ravel()).min()<0):
        A=np.zeros_like(M)
    plain=unit(T.mean(0)).reshape(n,n)
    pooled=unit(W.mean(0)).reshape(n,n)
    err=feasible_error(A,M,lag)
    def worst(A):return float((T@A.ravel()).min())
    out=Certificate(A,p,worst(A),la.norm(w),pooled,worst(pooled),plain,worst(plain),Q.shape[1],err)
    if not (-1.e-8<=out.gap<1.e-6 and out.err<1.e-8):
        raise ArithmeticError(f'uncertified interval {out.lo} {out.hi} error {err}')
    return out

def pairs(B):
    i,j=np.triu_indices(B.shape[1],1)
    return B[:,i].astype(float).T-B[:,j].astype(float).T
