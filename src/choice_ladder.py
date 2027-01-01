"""Evaluate the same predictions at flash, target set and command level.

All cycles must be complete and have k targets. A whole target set need not
uniquely identify a candidate. Use the original candidate masks. Credit ties
fractionally and retain item-level outputs for paired downstream evaluation.
"""
import numpy as np
from scipy.stats import rankdata
from scipy.special import comb


def lexicographic(primary,secondary):
    """Exactly preserve weak order of (primary,secondary) pairs across rows."""
    a,b=map(np.asarray,(primary,secondary))
    if a.shape!=b.shape or not a.size or a.dtype.kind not in 'iuf' or b.dtype.kind not in 'iuf':
        raise ValueError('Provide paired numeric ranks')
    if not np.isfinite(a).all()or not np.isfinite(b).all():raise ValueError('Nonfinite priorities')
    i=np.lexsort((b.ravel(),a.ravel()))
    different=np.r_[True,(a.ravel()[i[1:]]!=a.ravel()[i[:-1]])|(b.ravel()[i[1:]]!=b.ravel()[i[:-1]])]
    z=np.empty(len(i),int);z[i]=np.cumsum(different)
    return z.reshape(a.shape)


def _auc(x,y):
    r=rankdata(x,axis=-1,method='average')
    p=y.sum(-1)
    return (2*(r*y).sum(-1)-p*(p+1))/(2*p*(x.shape[-1]-p))


def targets(score,truth):
    """Score and binary truth: [decision, repetition, flash]."""
    x,y=map(np.asarray,(score,truth))
    if x.ndim!=3 or x.shape!=y.shape or not x.size or x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
        raise ValueError('Expected matched scores and masks, 3D')
    if not np.isin(y,[0,1]).all():raise ValueError('Need binary roles')
    m,r,n=y.shape
    y=y.astype(bool)
    k=int(y[0,0].sum())
    if not 0<k<n or not np.all(y.sum(2)==k):raise ValueError('Need one fixed positive target count < cycle width')
    h=np.partition(x,n-k,axis=2)[:,:,n-k,None]
    tied=x==h;above=x>h
    remaining=k-above.sum(2)
    chances=remaining/tied.sum(2)
    prob=above+tied*chances[:,:,None]
    recall=(prob*y).sum(2)/k
    # All above-cutoff entries must be true; below-cutoff entries must be false.
    possible=~((above&~y)|((x<h)&y)).any(2)
    perfect=possible/comb(tied.sum(2),remaining)
    return dict(pooled_auc=float(_auc(x.ravel(),y.ravel())),
                command_auc=_auc(x.reshape(m,-1),y.reshape(m,-1)),
                cycle_auc=_auc(x,y),target_recall=recall,exact_set=perfect)


def winners(raw,prior=None):
    """Boolean candidate winners, optionally restricting to tied prior maxima."""
    s=np.asarray(raw)
    if s.ndim!=3 or not s.size or s.dtype.kind not in 'iuf' or not np.isfinite(s).all():
        raise ValueError('Need [decision, prefix, candidate] scores')
    if prior is not None:
        z=np.asarray(prior)
        if z.shape!=(len(s),s.shape[2])or not np.isfinite(z).all():
            raise ValueError('Prior must match decisions and options')
        ok=z==z.max(1,keepdims=True)
        if s.dtype.kind in 'iu':s=np.where(ok[:,None,:],s,np.iinfo(s.dtype).min)
        else:s=np.where(ok[:,None,:],s,-np.inf)
        return ok[:,None,:]&(s==s.max(2,keepdims=True))
    return s==s.max(2,keepdims=True)


def credit(mask,answer):
    a,b=map(np.asarray,(mask,answer))
    if (a.ndim!=3 or a.dtype.kind!='b'or b.shape!=(len(a),)or b.dtype.kind not in 'iu'
            or not a.any(2).all() or (b<0).any()or(b>=a.shape[2]).any()):
        raise ValueError('Need nonempty winner sets with valid answers')
    return a[np.arange(len(a)),:,b]/a.sum(2)


def choice_path(membership,score,width,prior=None):
    """Return all winning sets using exact integer sums of binary float scores.

    membership[d,t,c] indicates candidate c in flash t of command d. Every
    candidate must receive the same number of flashes in each complete cycle.
    """
    a=np.asarray(membership);s=np.asarray(score)
    if a.ndim!=3 or s.shape!=a.shape[:2]or not a.size or not np.isin(a,[0,1]).all():
        raise ValueError('Need binary candidate memberships and matching scores')
    if type(width)!=int or width<2 or a.shape[1]%width or s.dtype.kind not in 'iuf' or not np.isfinite(s).all():
        raise ValueError('Invalid scores or incomplete cycle')
    if s.dtype.kind=='f' and s.dtype.itemsize>8:raise ValueError('Use up to binary64 scores')
    c,t,u=a.shape;r=t//width
    k=int(a[0,:width,0].sum())
    if not 0<k<width or not (a.reshape(c,r,width,u).sum(2)==k).all():
        raise ValueError('Unbalanced candidate exposure')
    idx=np.nonzero(a.transpose(0,2,1))[2].reshape(c,u,r*k)
    ok=np.ones((c,u),bool)
    if prior is not None:
        p=np.asarray(prior)
        if p.shape!=ok.shape or p.dtype.kind not in 'iufb' or not np.isfinite(p).all():
            raise ValueError('Mismatched priority')
        ok=p==p.max(1,keepdims=True)
    pred=np.zeros((c,r,u),bool)
    for j in range(c):
        if s.dtype.kind=='f':
            q=[float(x).as_integer_ratio()for x in s[j]]
            scale=max(b for _,b in q)
            values=np.array([x*(scale//b)for x,b in q],object)
        else:values=np.array([int(x)for x in s[j]],object)
        exposed=values[idx[j,ok[j]]]
        z=exposed.cumsum(1)[:,k-1::k]
        pred[j, :,ok[j]]=z==z.max(0)
    return pred
