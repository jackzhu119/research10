"""S274. Forward forecasts for replay of a latent permutation.

If A is the product of earlier pass likelihoods (by slot and label),
the assignment probability is proportional to prod_j A[j,pi(j)].
During a pass j, let F(S) be the permanent for earlier rows and columns
S with the current pass observations included. Let B(T) be the permanent
on rows |T|..n-1 and columns outside T using A alone. Then the unnormalized
mass of label c on row j is

 A[j,c] sum_{|S|=j,c not in S} F(S) B(S union {c}).

Every permutation with that label occurs once. After issuing the forecast
multiply row j by its observation likelihood and advance F. B needs no
update because its rows have no new observations yet. For each full pass
each traversal touches sum_j binom(n,j)(n-j) = n*2**(n-1) edges.
This reuses standard permanent subset recurrences, with a moving boundary.
Column weights, original frequencies and likelihoods are nonnegative.
Partition and chain checks concern the working sensor model, not truth.
"""
from pathlib import Path
from functools import lru_cache
import ctypes,tempfile,subprocess
import numpy as np

@lru_cache(maxsize=1)
def engine():
    with tempfile.TemporaryDirectory()as temp:
        dest=Path(temp)/'replay.so'
        subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',
              str(Path(__file__).with_suffix('.cpp')),'-o',str(dest)],check=True)
        f=ctypes.CDLL(str(dest)).sweep
    ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    f.argtypes=[ctypes.c_int]*2+[ptr]*4
    f.restype=ctypes.c_int
    return f

def sweep(prior,obs):
    """One pass, optionally batched. Return row probabilities and log evidence."""
    a=np.asarray(prior,float);v=np.asarray(obs,float)
    if a.ndim<2 or v.shape!=a.shape or a.shape[-2]!=a.shape[-1]:raise ValueError
    n=a.shape[-1]
    if not 1<=n<=20 or a.size==0:raise ValueError
    count=a.size//n**2
    if count>=2**30:raise ValueError
    def norm(x):
        if not np.isfinite(x).all() or x.min()<0:raise ValueError
        m=x.max(-1,keepdims=True)
        if m.min()<=0:raise ValueError('empty row')
        return np.ascontiguousarray(x/m),m
    w,b=norm(a);e,c=norm(v)
    p=np.empty(w.shape);z=np.empty(w.shape[:-2]+(2,))
    status=engine()(n,count,w,e,p,z)
    if status:raise ArithmeticError(('empty support or ill-conditioned partition',status))
    log=np.log((p*e).sum(-1))+np.log(c[...,0])
    if not np.isfinite(log).all():raise ArithmeticError('impossible path')
    np.testing.assert_allclose(log.sum(-1),(np.log(z[...,1])-np.log(z[...,0]))+np.log(c[...,0]).sum(-1),
                               rtol=1.e-12,atol=1.e-11)
    np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-13,rtol=0.)
    return p,log

def assignments(obs,*,rule='replay'):
    """B streams x passes x n x n. Index observations in visit order."""
    y=np.asarray(obs,float)
    if y.ndim!=4 or y.shape[-1]!=y.shape[-2] or not y.size:raise ValueError
    m,r,n,_=y.shape
    w=np.ones((m,n,n));p=np.empty_like(y);log=np.empty(y.shape[:-1])
    if rule not in ('replay','redraw','phase','slots'):raise ValueError
    if not np.isfinite(y).all() or y.min()<0:raise ValueError
    for j in range(r):
        v=y[:,j]
        if rule=='slots':
            p[:,j]=w/w.sum(-1,keepdims=True)
            h=(p[:,j]*v).sum(-1)
            if h.min()<=0:raise ArithmeticError('impossible path')
            log[:,j]=np.log(h)
        else:
            if rule=='phase':
                # Row k in pass j is assumed to be original slot (k+j) mod n.
                w=np.roll(w,-int(j>0),axis=1)
            p[:,j],log[:,j]=sweep(w,v)
        if rule!='redraw':
            w*=v
            if not np.isfinite(w).all() or w.max(-1).min()<=0:raise ArithmeticError
            w/=w.max(-1,keepdims=True)
    return p,log

def mixed(a,b):
    """Half prior on two laws. Strictly past log-odds, no selected cutoff."""
    p,h=a;q,k=b
    if h.shape!=k.shape or p.shape!=q.shape or p.shape[:-1]!=h.shape or h.ndim!=3:raise ValueError
    x=(h-k).reshape(len(h),-1)
    s=np.zeros_like(x);s[:,1:]=x[:,:-1].cumsum(1)
    u=s.reshape(h.shape)
    den=np.logaddexp(0.,u)
    alpha=np.exp(u-den)
    z=alpha[...,None]*p+np.exp(-den)[...,None]*q
    l=np.logaddexp(h+u,k)-den
    goal=np.logaddexp(h.sum((1,2)),k.sum((1,2)))-np.log(2.)
    np.testing.assert_allclose(l.sum((1,2)),goal,atol=1.e-11,rtol=1.e-12)
    return z,l,alpha
