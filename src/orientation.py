"""Independent-replicate moments of a hidden permutation, S291.

Rows and columns may have arbitrary additive vector offsets. No choice
of assignment, target frequency or direction enters the estimators.
For K >= 3 the third-order interaction has a built-in orientation.

Let Q = I - 11'/K, L = Q (x) Q, e_p = vec(P_p-11'/K). For a uniform
permutation p, E e_p^tensor3 = K/[(K-1)(K-2)] sum_i (L[:,i])^tensor3.
To see this, contract the tensor with three doubly centered matrices.
Any invariant third-order product after summing over row and column
permutations reduces to the same-entry sum. Indeed, in each coordinate
separately, a singleton index summing freely gives zero. Inclusion-
exclusion on the unequal-index restrictions therefore leaves just the
all-equal partition. The scalar follows by contracting against e_identity
three times: the third central moment of a random permutation's number
of fixed points is 1 by the first three factorial moments. The same-entry
sum at identity is (K-1)(K-2)/K.

Restricted lower bound. Consider a homogeneous cubic form invariant to
additive offsets, unbiased for its noiseless value for any independent
zero-mean errors with arbitrary second and third moments, for all input
means constant within a cell. Its symmetric tensor T has T_iii=0
from arbitrary skew, and sum_{r in cell j} T_iir=0 for every i,j
from arbitrary variance. The latter follows even if the noiseless means
are constrained to offsets plus a scaled permutation, since these span
cell space. For a cell with <=2 replicates, summing T over three indices
all in that cell gives zero. Pull T back along the replication map,
obtaining a cell tensor D invariant to L in each argument. The identity
above says the uniform average response is proportional to sum D_iii.
If every cell has <=2 replicates it is zero. Such a form cannot orient
every permutation strictly. This says nothing about unrestricted
estimators, noise with known moments, or a mix of low and high counts.
"""
from dataclasses import dataclass
import numpy as np

def Lmat(k):
    if int(k)!=k or k<2:raise ValueError('K>=2')
    q=np.eye(k)-1./k
    return np.kron(q,q)

def mass(k):
    return float(k-1),float((k-1)*(k-2)/k)

def geometry(k,permutation):
    p=np.asarray(permutation)
    if not np.array_equal(np.sort(p),np.arange(k)):raise ValueError('permutation')
    return (np.eye(k)[p]-1./k).ravel()

@dataclass
class Moments:
    power:np.ndarray
    vector:np.ndarray
    raw_power:np.ndarray
    raw_vector:np.ndarray

def interaction(cells,metric=None):
    """Estimate sum x x' and sum x (x' M x) for doubly centered cell means.
    Cells are in row-major order. M must be fixed independently for the
    expectation guarantees. The sample estimates need not have either sign.
    """
    a=[np.asarray(t,dtype=float)for t in cells]
    k=int(np.sqrt(len(a)))
    if k*k!=len(a) or any(z.ndim!=2 or len(z)<3 for z in a):raise ValueError('need square and 3 replicates')
    p=a[0].shape[1]
    W=np.eye(p)if metric is None else np.asarray(metric,dtype=float)
    if W.shape!=(p,p)or not np.allclose(W,W.T):raise ValueError('symmetric metric')
    L=Lmat(k)
    m=np.stack([t.mean(0)for t in a])
    v=[];b=[]
    for x,mu in zip(a,m,strict=True):
        n=len(x);r=x-mu
        v.append(r.T@r/(n*(n-1)))
        b.append(((r@W*r).sum(1)@r)/(n*(n-1)*(n-2)))
    # v estimates Var(mean), b estimates the third central moment of
    # the mean. The factors implement products of distinct replicates
    # even when the independent errors are not identically distributed.
    V=np.stack(v)
    d=L@m
    R=d.T@d
    Q=R-np.einsum('i,ijk->jk',np.diag(L),V)
    z=(L*L).T@d
    raw=(d@W*d).sum(1)@d
    t=raw-np.einsum('ijk,kj,il->l',V,W,z)-2*np.einsum('ijk,ik->j',V,z@W)+2*(L**3).sum(0)@np.stack(b)
    return Moments(Q,t,R,raw)

def scalar(cells):
    """Vectorized scalar projections. Input (...,K*K,repeats), equal counts."""
    x=np.asarray(cells,float);n=x.shape[-1];m=x.shape[-2];k=int(np.sqrt(m))
    if k*k!=m or n<3:raise ValueError('shape or repeat count')
    L=Lmat(k)
    mu=x.mean(-1);r=x-mu[...,None]
    v=(r**2).sum(-1)/(n*(n-1))
    b=(r**3).sum(-1)/(n*(n-1)*(n-2))
    q=mu@L
    xx=(q**2).sum(-1);xxx=(q**3).sum(-1)
    return Moments(xx-v@np.diag(L),xxx-3*(q*(v@(L**2))).sum(-1)+2*b@(L**3).sum(0),xx,xxx)

def assignment_cells(letters,Y):
    letters=np.asarray(letters)
    k=len(letters)
    if letters.ndim!=2 or letters.size!=len(Y)or np.min(letters)<0 or np.max(letters)>=k:raise ValueError('layout')
    ix=(k*np.arange(k)[:,None]+letters).ravel()
    return [Y[ix==j]for j in range(k*k)]
