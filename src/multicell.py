"""Rank and allocation evidence given the realized margins of multiple position cells."""
import numpy as np
from rank_evidence import midrank,prefix_integral

def conditional(y,payoff,cells):
    """Retrospective fixed count audit. No label enters the choice of payoff."""
    y=np.asarray(y);u=np.asarray(payoff,float);g=np.asarray(cells)
    if (u.ndim!=2 or y.shape!=(len(u),) or g.shape!=y.shape or not np.isfinite(u).all()
         or np.any((u<0)|(u>1)) or not np.isin(y,np.arange(u.shape[1])).all()):raise ValueError
    e=np.eye(u.shape[1],dtype=int)[y];p=np.zeros_like(u)
    for v in np.unique(g):
        j=np.flatnonzero(g==v)
        left=e[j][::-1].cumsum(0)[::-1]
        p[j]=left/left.sum(1,keepdims=True)
    a=u[np.arange(len(y)),y]-(u*p).sum(1)
    return prefix_integral(a),p

def rank_audit(y,logits,cells):
    y=np.asarray(y);s=np.asarray(logits,float);g=np.asarray(cells)
    z=s-s.mean(1,keepdims=True)
    u=midrank(z,g)
    e,p=conditional(y,u,g)
    q,_=conditional(y,u,np.zeros(len(y)))
    top=s==s.max(1,keepdims=True)
    return dict(accuracy=top[np.arange(len(s)),y]/top.sum(1),
                log_e=np.diff(e,prepend=0.),quota=np.diff(q,prepend=0.),
                chance=p.max(1),available=(p.max(1)<1).astype(int))
