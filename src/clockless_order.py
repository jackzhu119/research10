"""S510. Order inference from temporal bins only. No sensor labels or times."""
import numpy as np
from interval_integral import assign


def unit(x):
    v=x-x.mean(axis=1,keepdims=True)
    a=v.reshape(len(v),-1)
    scale=np.linalg.norm(a,axis=1,keepdims=True)
    return np.divide(a,scale,out=np.zeros_like(a),where=scale>0)


def cone(a,b,g):
    """Squared length projected onto the positive hull of two unit vectors.

    a and b are inner products with the query. g is the cosine between
    dictionary entries. A zero-length centered vector uses zero correlations.
    The interior coefficients are proportional to (a-g*b,b-g*a).
    Otherwise the projection lies on one of the two rays (or their vertex).
    """
    boundary=np.maximum(0.,np.maximum(a,b))**2
    good=(np.abs(g)<1)&(a>g*b)&(b>g*a)
    # Subtracting g*b first avoids an avoidable large cancellation for near-collinear axes.
    d=np.divide((a-g*b)**2,(1-g)*(1+g),out=np.zeros_like(a),where=good)
    return np.clip(np.where(good,b*b+d,boundary),0,1)


def scores(tensor):
    x=np.asarray(tensor,dtype=np.float64)
    if x.ndim!=3 or min(x.shape)<1 or len(x)<2 or x.shape[1]<4 or not np.isfinite(x).all():
        raise ValueError('at least two finite waveforms with four temporal bins')
    n,T,_=x.shape
    best=np.zeros((n,n))
    # The left (source suffix) and right (receiver prefix) vectors at the same
    # integer lag are reused when comparing two neighboring possible shifts.
    for lag in range(1,T//2+1):
        m=T-lag
        left=unit(x[:,lag:])
        right=unit(x[:,:-lag])
        cross=left@right.T
        best=np.maximum(best,(m-1)*np.maximum(cross,0)**2)
        if lag==1:continue
        inner_r=unit(x[:,1:1+m])
        inner_l=unit(x[:,lag-1:-1])
        gr=np.sum(right*inner_r,axis=1)[None,:]
        gl=np.sum(left*inner_l,axis=1)[:,None]
        forward=cone(cross,left@inner_r.T,gr)
        backward=cone(cross,inner_l@right.T,gl)
        best=np.maximum(best,(m-1)*(forward+backward)/2)
    return best


def route(tensor):
    return assign(scores(tensor))


def encode(solution):
    first,path,successors=solution
    n=len(successors)
    return np.r_[first,path if path is not None else np.full(n,-1,int),successors].astype(np.int32)


def inference(x):
    return encode(route(x))
