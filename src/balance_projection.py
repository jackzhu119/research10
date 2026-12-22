"""Nonnegative exact balance with maximal effective sample size and sharp sensitivity.

Use the cone C={w >= 0 : Z.T w=0}. Let u=projection_C 1. From the cone
projection identities, u.T 1 = ||u||^2 and 1-u lies in the polar cone.
Every feasible nonzero w therefore has effective size (1.T w)^2/(w.T w)
at most ||u||^2, with equality for w proportional to u. If u=0 normalized
balance is infeasible. To impose q.T w<=0 when q.T u>0, projection onto
the intersection must bind that inequality: otherwise the segment toward
u would improve distance while staying feasible. Append q as an equality.
The resulting effective-size ratio is a sharp deterministic sensitivity,
not a confidence level.

We solve the primal quadratic program with orthonormalized equalities Q,
checking feasibility, stationarity and complementary slackness. As a second
solver, minimize the dual 0.5 ||positive_part(1-Q a)||^2 by BFGS. Its
gradient is -Q.T positive_part(1-Q a). The original NNLS approach could
produce large cancelling dual values on cells with no feasible overlap.
This is classical cone projection and quadratic balancing. Tolerances below
check only numerical linear algebra, never signal quality or performance.
"""
import numpy as np
from scipy.optimize import minimize
import clarabel
from scipy import sparse
from scipy.linalg import orth

def project(z):
    x=np.asarray(z,float)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('constraints')
    n=len(x)
    if n==0:return np.empty(0)
    scale=np.linalg.norm(x,axis=0)
    v=scale>0
    q=orth(x[:,v]/scale[v]) if v.any() else np.empty((n,0))
    if q.shape[1]==n:return np.zeros(n)
    if not q.shape[1]:return np.ones(n)
    k=q.shape[1]
    opt=clarabel.DefaultSettings()
    opt.verbose=False
    opt.tol_gap_abs=1.e-11;opt.tol_gap_rel=1.e-11;opt.tol_feas=1.e-11
    h=sparse.eye(n,format='csc')
    mat=sparse.vstack((sparse.csc_matrix(q.T),-h),format='csc')
    cones=[clarabel.ZeroConeT(k),clarabel.NonnegativeConeT(n)]
    sol=clarabel.DefaultSolver(h,-np.ones(n),mat,np.zeros(n+k),cones,opt).solve()
    if sol.status not in (clarabel.SolverStatus.Solved,clarabel.SolverStatus.AlmostSolved):
        raise ArithmeticError(sol.status)
    w=np.asarray(sol.x);lag=np.asarray(sol.z)
    if np.min(w)<-1.e-7 or np.min(lag[k:])< -1.e-7:raise ArithmeticError('negative weight or multiplier')
    np.testing.assert_allclose(w-1+q@lag[:k]-lag[k:],0,rtol=0,atol=1.e-6)
    np.testing.assert_allclose(w*lag[k:],0,rtol=0,atol=1.e-6)
    # Dual with the nonnegative orthant minimized out.  Its gradient
    # follows from the squared positive part being continuously differentiable.
    def dual(a):
        u=np.maximum(1-q@a,0)
        return .5*(u@u),-q.T@u
    check=minimize(dual,np.zeros(k),method="BFGS",jac=True,options={"gtol":1.e-11,"maxiter":3000})
    compare=np.maximum(1-q@check.x,0)
    np.testing.assert_allclose(w,compare,rtol=0,atol=2.e-5)
    if np.max(abs(w))<1e-8:return np.zeros(n)
    w=np.maximum(w,0)
    np.testing.assert_allclose(w.sum(),w@w,rtol=1e-7,atol=1e-7)
    np.testing.assert_allclose(w@q,0,atol=1e-7,rtol=0)
    return w

def reversal(z,outcome,w):
    r=np.asarray(outcome,float)
    if r.shape!=w.shape or not np.isfinite(r).all() or w.sum()<=0:raise ValueError
    if r@w<=0:return 1.
    u=project(np.column_stack([z,r]))
    if u.sum()==0:return 0.
    if abs(u@r/u.sum())>1e-6 or u.sum()>w.sum()+1e-6:raise ValueError('sensitivity')
    return min(1.,u.sum()/w.sum())

def design(day,hand,mode,features):
    d=np.asarray(day);y=np.asarray(hand);m=np.asarray(mode)
    g=np.asarray(features,float)
    if g.ndim!=2 or len(g)!=len(y) or y.shape!=d.shape or m.shape!=d.shape or not np.isfinite(g).all():raise ValueError
    if not set(y)<=set([-1,1]) or not set(m)<=set([-1,1]):raise ValueError('unrecognized side or mode')
    blocks=[]
    for j in np.unique(d):
        use=d==j
        blocks.append((y*use)[:,None])
        for side in [-1,1]:
            pick=use&(y==side)
            v=np.zeros((len(y),g.shape[1]+1))
            if pick.any():
                v[pick,0]=m[pick]
                v[pick,1:]=m[pick,None]*(g[pick]-g[pick].mean(0))
            blocks.append(v)
    return np.column_stack(blocks) if blocks else np.empty((0,0))
