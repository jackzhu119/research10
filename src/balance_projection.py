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

For the computation C^polar = range(Z) - nonnegative orthant. Eliminate
the free coefficients by the orthogonal complement P of range(Z). Solve
min_{v>=0} ||P(1+v)||^2 by nonnegative least squares. Its residual u=P(1+v)
is nonnegative by stationarity, Z.T u=0 and v.T u=0. Verify directly.
This is classical cone projection and quadratic balancing. Tolerances below
check only numerical linear algebra, never signal quality or performance.
"""
import numpy as np
from scipy.optimize import nnls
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
    p=np.eye(n)-q@q.T
    dual,_=nnls(p,-p.sum(1),maxiter=max(100,20*n))
    w=p@(1+dual)
    if np.min(w)<-1e-7 or np.max(abs(w*dual))>1e-6:raise ValueError('cone optimality')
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
