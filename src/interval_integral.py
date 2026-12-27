"""S492. Physical interval averages and directed matching of binned events."""
from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment


def projection(grid,step):
    """Average a piecewise constant signal over complete nominal spacings.

    A row is exact for arbitrary native samples if both new edges are
    old edges. Otherwise it uses the observed value on each old bin.
    """
    t=np.asarray(grid)
    if t.ndim!=1 or t.dtype.kind!='i' or len(t)<3 or (np.diff(t)<=0).any():
        raise ValueError('increasing integer endpoints')
    if not isinstance(step,(int,np.integer))or step<=0:raise ValueError('nominal sample step')
    t=t-t[0]
    u=np.arange(0,t[-1]+1,step)
    if len(u)<4:raise ValueError('need at least three intervals')
    lo=np.maximum(u[:-1,None],t[None,:-1])
    hi=np.minimum(u[1:,None],t[None,1:])
    q=np.maximum(hi-lo,0)
    if not np.all(q.sum(1)==step):raise ValueError('partial reconstruction')
    return q/step,np.isin(u,t)


def matrix_score(v,step):
    a=np.asarray(v,dtype=float)
    if a.ndim!=3 or not 0<step<a.shape[1]-1 or not np.isfinite(a).all():
        raise ValueError('event, temporal bin and sensor dimensions')
    n=len(a)
    def center(x):return (x-x.mean(1,keepdims=True)).reshape(n,-1)
    A=center(a[:,step:]);B=center(a[:,:-step])
    norm=np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(B,axis=1))
    return np.divide(A@B.T,norm,out=np.full_like(norm,-1.),where=norm>0)


def assign(score):
    n=len(score)
    if not n or score.shape!=(n,n)or not np.isfinite(score).all():raise ValueError('square score matrix')
    cost=np.zeros((n+1,n+1))
    cost[:n,:n]=score
    np.fill_diagonal(cost,-np.inf)
    i,j=linear_sum_assignment(cost,maximize=True)
    if not np.array_equal(i,np.arange(n+1))or j[n]==n:
        raise ValueError('assignment failed')
    first=j[n];path=[];u=first
    while u!=n:
        path.append(u);u=j[u]
        if len(path)>n:raise ValueError('invalid route')
    return first,np.array(path)if len(path)==n else None,j[:n]


def predict(v,grid,step,method='integral'):
    if method=='integral':
        op,_=projection(grid,step)
        return assign(matrix_score(op@v,1))
    if method=='single':
        lag=int(np.rint(step/np.diff(grid).mean()))
        return assign(matrix_score(v,lag))
    if method=='previous':
        return assign(np.maximum.reduce([matrix_score(v,s)for s in range(1,5)]))
    raise ValueError(method)


def units(grid):
    t=np.asarray(grid)
    t=t-t[0];j=np.arange(t[-1])
    u=(j>=t[:-1,None])&(j<t[1:,None])
    return u/np.diff(t)[:,None]


def population_cosine(original,gap,lag):
    """Ratio of expected dot product and RMS norms on a white sample clock.

    This is the population value, not the expected maximum over finite
    receivers. It is not conditioned on the labels or the response.
    """
    x=original[lag:];y=original[:-lag]
    a=np.pad(x,((0,0),(0,gap)))
    b=np.pad(y,((0,0),(gap,0)))
    a=a-a.mean(0)
    b=b-b.mean(0)
    return np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b))


@lru_cache(None)
def theory(grid,step,gap,method):
    m=units(grid)
    if method=='previous':lags=range(1,5)
    elif method=='integral':
        m=projection(grid,step)[0]@m
        lags=(1,)
    elif method=='single':lags=(int(np.rint(step/np.diff(grid).mean())),)
    else:raise ValueError('observer')
    return max(population_cosine(m,gap,lag)for lag in lags)
