"""S365/366. Literal path and stationary comparison, independent of the
inherited-weight recursion. Small finite cone programs with explicit
post-solve checks. All numerical certificates use floating point here.

For nonnegative flows x subject to A x=b, maximize sum_h H((Mx)_h).
Rows in a group h are masses of words after that prefix, without
division by prefix mass. Homogeneity accounts for its probability.
The upper program is
 min b'y,    A'y >= M'u,   u_hj >= z_hj^2,  W'z_h=1.
It is a second-order cone program. Strictly positive x is available
in the examples. For ANY y and normalized z, adding the maximum positive
violation of M'(z^2)<=A'y to b'y gives an upper bound when sum x=1.
An inequality multiplier estimates the primal x. Project back to affine
constraints, mix with a positive feasible point if needed. The feasible
primal word objective at memory m bounds the relaxed problem from below,
NOT the infinite-past problem. Evaluate the actual stationary Markov
extension separately for the latter.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from collections import defaultdict
import clarabel
from overlap_capacity import tensor,reward,stationary

def flow_constraints(p,d):
    k=len(p)
    if d<1:raise ValueError('word length')
    n=k**(d-1)
    a=sp.kron(sp.eye(n),np.ones((1,k)),format='csr')-sp.hstack([sp.eye(n)]*k,format='csr')
    c=sp.kron(sp.eye(k),np.ones((1,n)))
    return sp.vstack([a[:-1],c],format='csr'),np.r_[np.zeros(n-1),p]
def program(A,b,M,W,initial,tol=2.e-10,*,witness=None):
    # variables y, u, z
    A=sp.csc_matrix(A);M=sp.csc_matrix(M);W=np.asarray(W,float)
    d,n=A.shape;r=M.shape[0];g=r//len(W)
    if g*len(W)!=r or len(W)==0 or d==0 or r==0:raise ValueError('shape')
    if not np.isclose(W.sum(),1.) or W.min()<=0:raise ValueError('weights')
    x0=np.asarray(initial,float)
    assert x0.shape==(n,)and x0.min()>0 and np.max(abs(A@x0-b))<1.e-10
    sub=sp.kron(sp.eye(g),W.reshape(1,-1),format='csc')
    E=sp.hstack([sp.csc_matrix((g,d+r)),sub],format='csc')
    B=sp.hstack([-A.T,M.T,sp.csc_matrix((n,r))],format='csc')
    C=sp.hstack([sp.csc_matrix((3*r,d)),sp.kron(sp.eye(r),[[-1.],[-1.],[0.]]),
            sp.kron(sp.eye(r),[[0.],[0.],[-2.]])],format='csc')
    C=sp.vstack([E,B,C],format='csc')
    rhs=np.r_[np.ones(g),np.zeros(n),np.tile([1.,-1.,0.],r)]
    obj=np.r_[b,np.zeros(2*r)]
    opts=clarabel.DefaultSettings()
    opts.verbose=False;opts.max_iter=250;opts.max_threads=1
    opts.tol_gap_abs=opts.tol_gap_rel=opts.tol_feas=tol
    cones=[clarabel.ZeroConeT(g),clarabel.NonnegativeConeT(n)]+[clarabel.SecondOrderConeT(3)for _ in range(r)]
    sol=clarabel.DefaultSolver(sp.csc_matrix((d+2*r,)*2),obj,C,rhs,cones,opts).solve()
    if str(sol.status)not in ('AlmostSolved','Solved','InsufficientProgress'):
        raise RuntimeError(str(sol.status))
    y=np.array(sol.x[:d]);z=np.array(sol.x[d+r:]).reshape(g,-1)
    z/=z@W[:,None]
    err=max(0.,np.max(M.T@(z*z).ravel()-A.T@y))
    upper=b@y+err
    if witness is not None:witness.update(z=z.copy(),price=y.copy())
    x=np.asarray(sol.z[g:g+n])
    x+=A.T@spsolve((A@A.T).tocsc(),b-A@x)
    mix=max(0.,np.max(-x/x0))
    x=(x+mix*x0)/(1+mix)
    x=np.maximum(x,0.)
    lower=np.sum(reward((M@x).reshape(g,-1),W))
    residual=max(np.max(abs(A@x-b)),abs(x.sum()-1),np.max(abs(z@W-1)))
    if not(residual<1.e-8 and lower<=upper+1.e-8 and np.isfinite(upper)):
        raise ValueError((sol.status,lower,upper,residual))
    return dict(primal=lower,upper=upper,slack=upper-lower,correction=err,residual=residual,
                  mix=mix,cones=r,dimension=n,iterations=sol.iterations,status=str(sol.status)),x
def stationary_problem(p,L,m,W=None):
    k=len(p);p=np.asarray(p,float);d=m+L
    if W is None:W=np.full(k**L,1/k**L)
    W=np.asarray(W,float)
    x0=tensor(p,d);A,b=flow_constraints(p,d)
    s,x=program(A,b,sp.eye(k**d),W,x0)
    z=x.reshape(-1,k).sum(axis=1)
    if min(z)<=0:
        x=(1-1.e-10)*x+1.e-10*x0
    contexts=x.reshape(-1,k)
    law=contexts/contexts.sum(axis=1,keepdims=True)
    # The Markov continuation after any (m+L-1)-history changes only
    # through the last (m+L-1) letters. Evaluate L next actions only.
    ix=np.arange(k**(d-1))[:,None]
    P=np.ones((len(ix),k**L))
    idx=np.arange(k**L)
    for j in range(L):
        y=(idx//k**(L-1-j))%k
        P*=law[ix,y];ix=(k*ix+y)%len(ix)
    f=contexts.sum(axis=1)@reward(P,W)
    assert f<=s['primal']+1.e-7
    if d<=5:
        # Independent longer-word extension check when inexpensive.
        np.testing.assert_allclose(contexts.sum(axis=1)@P,x.reshape(k**L,-1).sum(1),atol=1.e-9)
    return dict(k=k,L=L,m=m,extension=f,remaining=s['upper']-f,
                 min_prob=law.min(),max_prob=law.max(),**s),x
def masses(paths,k,L):
    # Each column is one complete assignment path. Incomplete prefixes
    # contribute no rows, even when they have positive probability.
    paths=np.asarray(paths,int);n,t=paths.shape
    if paths.min()<0 or paths.max()>=k:raise ValueError('alphabet')
    rows=[];cols=[];offset=0
    for j in range(t-L+1):
        g=defaultdict(list)
        for i,p in enumerate(paths):
            w=0
            for a in p[j:j+L]:w=w*k+a
            g[tuple(p[:j])].append((i,w))
        for v in g.values():
            if len({i[1]for i in v})<k**L:continue
            for i,w in v:rows.append(offset+w);cols.append(i)
            offset+=k**L
    return sp.csc_matrix((np.ones(len(rows)),(rows,cols)),shape=(offset,n))
def path_problem(paths,k=2,L=2,W=None):
    n=len(paths)
    if W is None:W=np.full(k**L,1/k**L)
    M=masses(paths,k,L);x0=np.full(n,1./n)
    if M.shape[0]==0:
        return dict(primal=0.,upper=0.,uniform=0.,residual=0.,slack=0.,cones=0,dimension=n),x0
    s,x=program(np.ones((1,n)),np.array([1.]),M,W,x0)
    s['uniform']=np.sum(reward((M@x0).reshape(-1,k**L),W))
    return s,x
