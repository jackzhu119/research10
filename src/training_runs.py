"""Counterfactual local label effects on simple overlap paths. No EEG features."""
import numpy as np


def profile(y,p=.8):
    z=np.asarray(y,dtype=float)
    if z.ndim==1:z=z[None]
    if not 0<=p<=1 or z.ndim!=2 or not np.isin(z,[0,1]).all():raise ValueError('binary roles')
    n=z.shape[1]
    pi=z.mean(1,keepdims=True)
    if np.any((pi==1)|(pi==0)):raise ValueError('need both roles')
    d=np.abs(np.subtract.outer(np.arange(n),np.arange(n)))
    w=p**d
    np.fill_diagonal(w,0.)
    r=(pi-z)@w
    k=z.sum(1)
    contrast=(r*z).sum(1)/k-(r*(1-z)).sum(1)/(n-k)
    covariance=-np.einsum('ij,ij->i',z-pi,(z-pi)@w)/(n*pi[:,0]*(1-pi[:,0]))
    np.testing.assert_allclose(contrast,covariance,rtol=1.e-13,atol=1.e-13)
    return r,contrast,float(w.sum()/(n*(n-1)))


def train_runs(parts):
    """For a query in fold f, nearest-other-f indices form excluded endpoints.

    The two open intervals on either side contain training examples only.
    Query labels are never needed in evaluating a single query.
    """
    g=np.asarray(parts)
    if g.ndim!=1 or g.dtype.kind not in 'iu':raise ValueError('integral folds')
    l=np.empty(len(g),int);r=np.empty(len(g),int)
    for x in np.unique(g):
        i=np.flatnonzero(g==x)
        l[i]=np.r_[0,i[:-1]+1];r[i]=np.r_[i[1:],len(g)]
    return l,r


def scores(y,part,k):
    """Independent reference. Two training sums, zero queried-label weight."""
    y=np.atleast_2d(y)
    n=len(part)
    if y.ndim!=2 or y.shape[1]!=n or not 0<k<n or not np.isin(y,[0,1]).all():raise ValueError('binary roles')
    left,right=train_runs(part)
    ix=np.arange(n)
    acc=np.pad(np.cumsum(y,axis=1),[(0,0),(1,0)])
    positives=acc[:,ix]-acc[:,left]+(acc[:,right]-acc[:,ix+1])
    count=right-left-1
    return (k-positives)/(n-count)


def stats(y,part,k):
    if not np.isin(y,[0,1]).all():raise ValueError('binary')
    a=np.asarray(y,bool)
    if a.ndim==1:a=a[None]
    if not (a.sum(1)==k).all():raise ValueError('quota')
    z=scores(a,part,k)
    u=np.zeros(len(a));m=np.zeros(len(a))
    for f in np.unique(part):
        use=part==f
        b=a[:,use]
        pos=b.sum(1)
        den=pos*(use.sum()-pos)
        valid=den>0
        q=z[:,use]
        # Compute row-wise midranks. Every held-fold label used only for evaluation.
        from scipy.stats import rankdata
        rank=rankdata(q,axis=1)
        credit=(rank*b).sum(1)-.5*pos*(pos+1)
        u[valid]+=credit[valid]/den[valid];m+=valid
    r,d,uniform=profile(a)
    return dict(auc=u.sum()/m.sum(),sets=m.mean(),deficit=d.mean(),
          paired=(a[:,:-1]&a[:,1:]).mean(),expected_uniform=uniform)


def counterfactual(n,quota,repetitions,rng,draws=512):
    if n!=12*repetitions or quota!=2*repetitions:raise ValueError('expected 2 per rotation')
    d=rng.random((draws,repetitions,12)).argsort(2)<2
    r=rng.random((draws,n)).argsort(1)<quota
    return d.reshape(draws,n),r
