"""Look for a label-dependent omission centered on one retained event.

If d = a + b*v with b > 0, where v is 1 on the edges incident to
the target and 0 elsewhere, centering removes a, then Cauchy-Schwarz
gives the unique best centered correlation at v. For n >= 4, distinct
edge templates are nonconstant and cannot be positive affine copies.
Assumes at most one target per sequence. No rate or gap size required.
"""
import numpy as np


def gap_score(ticks):
    t=np.asarray(ticks)
    if t.ndim!=1 or len(t)<4 or t.dtype.kind not in 'fiu' or not np.isfinite(t).all():
        raise ValueError('supply at least four distinct chronological onsets')
    d=np.diff(t.astype(float))
    if not np.all(d>0):raise ValueError('strict onset order')
    # m = number of edges, k = number incident to each event.
    m=len(d)
    k=np.full(len(t),2);k[[0,-1]]=1
    incident=np.r_[d,0]+np.r_[0,d]
    return (m*incident-k*d.sum())/np.sqrt(k*(m-k))


def insertion(ticks,missing):
    """Identify a regular clock only when the inferred omissions fit it exactly.

    Return the reconstructed sample grid and the observed subset of it.
    This does not recover stimulus identities or the truth of omitted roles.
    """
    t=np.asarray(ticks)
    if t.dtype.kind not in 'iu' or not isinstance(missing,(int,np.integer)) or missing<1:
        raise ValueError('integer onsets and positive number of omissions')
    h=gap_score(t)
    top=np.flatnonzero(h==h.max())
    if len(top)!=1:return None
    v=int(top[0])
    q=np.arange(len(t)-1)
    incident=(q==v)|(q+1==v)
    d=np.diff(t.astype(np.int64))
    unit=int(d.min())
    if not np.all(d[~incident]==unit)or not np.all(d[incident]>unit)or np.any(d%unit):return None
    added=d[incident]//unit-1
    if not np.all(added==added[0])or 2*added[0]!=missing:return None
    start=t[0].item()-(0 if v else int(added[0]*unit))
    grid=start+np.arange(len(t)+missing)*unit
    loc=np.searchsorted(grid,t)
    if not np.array_equal(grid[loc],t):return None
    if set(np.flatnonzero(~np.isin(grid,t)))!=set(range(loc[v]-missing//2,loc[v]+missing//2+1))-{loc[v]}:
        return None
    return grid,loc


def evaluate_score(scores,y):
    y=np.asarray(y);z=np.asarray(scores)
    if z.shape!=y.shape or z.ndim!=1 or y.dtype!=bool or y.sum()!=1 or not np.isfinite(z).all():
        raise ValueError('one target per valid score array')
    a=z[y].item()
    hit=int(a==z.max())/int(np.sum(z==z.max()))
    return dict(top=hit,auc=float(np.mean((a>z[~y])+.5*(a==z[~y]))),unique=int(np.sum(z==z.max())==1))
