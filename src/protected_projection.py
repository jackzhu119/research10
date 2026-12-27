"""S513. Preserve held linear scores, feature means and all uncentred second moments."""
import numpy as np
from scipy.stats import rankdata


def reflect(X,score):
    """Offset-free rank-1 update of the reflection around span(ones,score)."""
    x=np.asarray(X,float)
    s=np.asarray(score,float)
    if len(x)<2 or s.shape!=(len(x),)or not np.isfinite(x).all()or not np.isfinite(s).all():
        raise ValueError('finite flash matrix and one score per row')
    b=x.reshape(len(x),-1)
    z=s-s.mean()
    mean=b.mean(0)
    v=2*mean-b
    if np.ptp(s)>0:
        z=z/np.linalg.norm(z)
        v+=2*z[:,None]*(z@b)
    return v.reshape(x.shape)


def operate(x,w):
    a=x.reshape(len(x),-1).astype(float)
    if w.shape!=(a.shape[1],):raise ValueError('incompatible scores')
    s=a@w
    b=reflect(a,s)
    c=b.astype('float32')
    def error(p,q):return np.max(abs(p-q))/(np.max(abs(p))or 1.)
    def check(v):
        v=v.astype(float)
        t=v@w
        return dict(max_score=np.max(abs(s-t)),relative_score=error(s,t),
                 mean_change=error(a.mean(0),v.mean(0)),gram_change=error(a.T@a,v.T@v),
                 twice=error(a,reflect(v,t)))
    rec=dict(**check(b),**{'stored_'+k:q for k,q in check(c).items()})
    return c.reshape(x.shape),rec


def assign_prior(path,by_rank):
    n=len(path)
    if len(by_rank)!=n or not np.isfinite(by_rank).all()or not np.all((by_rank>=0)&(by_rank<=1)):raise ValueError('invalid probability vector')
    if np.all(path==-1):return np.full(n,.5)
    if not np.array_equal(np.sort(path),np.arange(n)):raise ValueError('not a path')
    return by_rank[np.argsort(path)]


def combine(s,p):
    if not np.isfinite(s).all()or p.shape!=s.shape or not np.all((0<=p)&(p<=1)):
        raise ValueError('invalid event scores')
    with np.errstate(divide='ignore'):
        return s+(np.log(p)-np.log1p(-p))


def credit(s,y):
    """Exact Mann-Whitney comparison count. Supports infinities from structural priors."""
    z=np.asarray(s).ravel()
    b=np.asarray(y).ravel()
    if b.dtype!=bool or b.shape!=z.shape or np.isnan(z).any():raise ValueError('binary outcome or scores')
    n=b.sum()
    if n==0 or n==len(b):raise ValueError('both roles needed')
    return float(rankdata(z)[b].sum()-n*(n+1)/2),int(n*(len(b)-n))


def restricted(s,y):
    """Compare different commands only at the same recovered flash position."""
    if y.shape!=s.shape or y.ndim!=2:raise ValueError('ordered matrix required')
    positive=y.any(0)
    negative=(~y).any(0)
    ok=positive&negative
    w=0.;n=0
    for j in np.flatnonzero(ok):
        h,k=credit(s[:,j],y[:,j]);w+=h;n+=k
    held=int(y[:,ok].size)
    return dict(credit=w,comparisons=n,auc=w/n if n else np.nan,positions=int(ok.sum()),
                supported=held,positive=int(y[:,ok].sum()),negative=int((~y[:,ok]).sum()))
