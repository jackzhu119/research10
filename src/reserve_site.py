"""Selecting one extra site for a fixed bipolar ERP derivation.
For core p,q and spare s a known single loss leaves (p,q), (p,s) or
(q,s). With fixed fitted two-site models, the worst *calibration*
criterion is exactly the minimum of these three entries. No assumption
about how often a sensor fails is needed. The ordering need not hold in
future data. This module does not decide whether a sensor is missing.
"""
from itertools import combinations
import numpy as np
from bipolar_choice import features,centered,label,choose,folds
from flash_lda import moments,head,margin
from count_ledger import pairs,rate

METHODS=('protected','intact','uniform','average')


def weights(x):
    a=np.asarray(x,float)
    if a.ndim!=1 or not len(a)or not np.isfinite(a).all():raise ValueError('Expected finite utilities')
    w=a>=a.max()-1.e-12
    return w/w.sum()


def alternatives(edges,scores):
    """Each row describes one extension of a highest-scoring original pair.
    Return site indices, indices of its three surviving pairs and the prior
    probability of the original pair. Returned site order is core, spare.
    """
    a=np.asarray(edges);v=np.asarray(scores,float)
    if a.ndim!=2 or a.shape[1]!=2 or a.dtype.kind not in 'iu' or len(a)<3:
        raise ValueError('Need a menu for at least three sites')
    n=int(a.max())+1
    if (n*(n-1)//2!=len(a)or not np.array_equal(a,list(combinations(range(n),2))) or
        v.shape!=(len(a),)or not np.isfinite(v).all()or np.any((v<0)|(v>1))):
        raise ValueError('Use all unordered pairs in index order, with mean calibration AUCs')
    idx={tuple(k):i for i,k in enumerate(a)}
    core=weights(v)
    trios=[];keep=[];prior=[]
    for j in np.flatnonzero(core):
        p,q=map(int,a[j])
        for s in sorted(set(range(n))-{p,q}):
            trios.append((p,q,s))
            # In each entry, remove first core, second core, spare respectively.
            keep.append([idx[tuple(sorted(z))]for z in [(q,s),(p,s),(p,q)]])
            prior.append(core[j])
    return np.asarray(trios),np.asarray(keep),np.asarray(prior)


def policy(edges,scores,intact=None):
    """Fast route without intact validation requires only the prior pair table."""
    t,ix,p=alternatives(edges,scores)
    u=np.asarray(scores)[ix]
    ranked={'protected':u.min(1),'uniform':np.zeros(len(t)),'average':u.mean(1)}
    if intact is not None:
        a=np.asarray(intact,float)
        if a.shape!=(len(t),)or not np.isfinite(a).all()or np.any((a<0)|(a>1)):
            raise ValueError('One valid intact mean calibration AUC per extension')
        ranked['intact']=a
    out={k:np.zeros(len(t))for k in ranked}
    for anchor in np.unique(ix[:,2]):
        use=ix[:,2]==anchor
        for name,x in ranked.items():out[name][use]=weights(x[use])*p[use]
    return t,ix,out


def form(x):
    """Measured 3-site inputs, time binned. Apply common average to those only."""
    a=features(x)
    if a.shape[1]!=3:raise ValueError('Need exactly three physical measurements')
    z=centered(a)
    return (z-z.mean(1,keepdims=True)).reshape(len(a),-1)


def fit(x,y):
    a=form(x)
    return head(moments(a,label(y,len(a))))


def predict(x,model):
    a=form(x)
    w,b=model
    if np.shape(w)!=(36,)or np.ndim(b)or not np.isfinite(w).all()or not np.isfinite(b):
        raise ValueError('Invalid three-site model')
    return margin(model,a)


def validate(x,y,plans):
    z=form(x);a=label(y,len(z))
    f=np.asarray(plans)
    if f.dtype.kind not in 'iu'or f.shape!=(8,len(a))or any(set(r)!=set(range(5))for r in f):
        raise ValueError('Expected eight complete five-fold plans')
    values=[]
    for r in f:
        for i in range(5):
            test=r==i
            s=head(moments(z[~test],a[~test]))
            v=margin(s,z[test])
            q=pairs(a[test],v,np.zeros(len(v),int))
            if not q[0]:raise ValueError('Insufficient validation support')
            values.append(rate(q))
    return np.mean(values)


def select(x,y,command,seed=725,run=None,compare_intact=True):
    """All calibration sites are needed for initial selection only.
    With compare_intact=False no three-site cross-validation is performed.
    """
    p=folds(command,seed,run)
    a=features(x)
    e,v,_=choose(a,y,command,p)
    u=v.mean(0)
    t,_,_=alternatives(e,u)
    cv=[validate(a[:,s],y,p)for s in t]if compare_intact else None
    return policy(e,u,cv)
