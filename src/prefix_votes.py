"""Decision-invariance checks for all *complete* repetition prefixes.

Input arrays contain only stimulus codes (zero-based, rows then columns)
and classifier scores. No target, text or BCI behavior available here.
"""
import numpy as np
from scipy.stats import rankdata


def check_grid(scores,codes,side=6):
    x=np.asarray(scores,float);c=np.asarray(codes)
    if not isinstance(side,int)or side<2 or x.ndim!=2 or c.shape!=x.shape or not x.size:
        raise ValueError('commands by slots, nonempty square display')
    if c.dtype.kind not in 'iu' or not np.isfinite(x).all() or x.shape[1]%(2*side):
        raise ValueError('finite scores and complete repetitions needed')
    n=len(x);r=x.shape[1]//(2*side);d=side
    u=c.reshape(n,r,2*d)
    if not (np.sort(u,axis=-1)==np.arange(2*d)).all():
        raise ValueError('every row and column must appear once per repetition')
    order=u.argsort(-1)
    z=np.take_along_axis(x.reshape(u.shape),order,axis=-1).reshape(n,r,2,d)
    sums=np.cumsum(z,axis=1)
    means=sums/np.arange(1,r+1)[None,:,None,None]
    projection=means-means.mean(-1,keepdims=True)
    rows=[]
    options=np.arange(d*d)
    a=((c[...,None]==options//d)|(c[...,None]==d+options%d)).astype(int)
    precision=[];ties=[];credit=[];margins=[]
    for k in range(1,r+1):
        v=c[:,:2*d*k]
        j=lambda b:np.take_along_axis(b.reshape(n,2*d),v,axis=-1)
        h=np.stack([x[:,:v.shape[1]],j(means[:,k-1]),j(projection[:,k-1])],axis=1)
        book=a[:,:v.shape[1]]
        # Independently sum each reconstructed time sequence.
        votes=h@book
        direct=(sums[:,k-1,0,:,None]+sums[:,k-1,1,None,:]).reshape(n,d*d)
        np.testing.assert_allclose(votes[:,0],direct,rtol=1.e-11,atol=1.e-10)
        votes-=votes.mean(-1,keepdims=True)
        err=np.ptp(votes-votes[:,0:1],axis=-1).max(1)
        prob=np.exp(votes-votes.max(-1,keepdims=True))
        prob/=prob.sum(-1,keepdims=True)
        precision.append(np.max(abs(prob-prob[:,0:1]),axis=(1,2)))
        win=votes>=votes.max(-1,keepdims=True)-1e-10
        ix,iy=np.triu_indices(d*d,1)
        dif=votes[...,ix]-votes[...,iy]
        order=(dif>1e-10).astype(int)-(dif< -1e-10)
        ties.append((order!=order[:,:1]).sum((1,2)))
        credit.append(win[:,0]/win[:,0].sum(-1,keepdims=True))
        margins.append(err)
        ranks2=np.rint(2*rankdata(h,axis=-1)).astype(np.int64)
        p=2*k
        rows.append(((ranks2@book)-p*(p+1))/(2*p*(v.shape[1]-p)))
    return dict(credit=np.stack(credit,axis=1),flash=np.stack(rows,axis=1),
                probability_error=np.stack(precision,axis=1),margin_error=np.stack(margins,axis=1),
                changed=np.stack(ties,axis=1))
