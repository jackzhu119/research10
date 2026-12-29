"""S622. Predict the AUC change due to re-expression of the same votes.

Scores x = a*1 + d*y + iid N(0,1), with target column y. Equal candidate
exposure makes P1=0 for the orthogonal contrast projector P. If every row
also has equal load, Py=y-mean(y)*1. Thus target minus nontarget mean
is unchanged. Its noise sd is ||P[i]-P[j]|| <= sqrt(2). Positive signal
then yields an equal or higher expected flash AUC, although every candidate
comparison is identical in every realization. Row load is checked, never
assumed. The general integral below applies to unequal layouts too.

For any other linear transform A preserving each contrast-space signal,
A v=v for v in range(P), so P A.T=P. Thus ||A.T h||^2 =
||P h||^2 + ||(I-P) A.T h||^2 for any real slot contrast h. P is a
simultaneous minimum variance transform in this restricted class under
isotropic noise. No distributional claim is made for measured EEG.
"""
from functools import lru_cache
import numpy as np
from scipy.special import ndtr
from flash_certificate import template,geometry,split
from vote_audit import two_axes


def _operator(a):
    v,n,k=split(a,np.eye(len(a)))
    return v


@lru_cache(maxsize=16)
def _law(rows,cols,source):
    a=np.frombuffer(source,dtype=np.uint8).reshape(rows,cols).astype(np.int64)
    p=_operator(a)
    u,ids,c=np.unique(a,axis=0,return_inverse=True,return_counts=True)
    ids=ids.ravel()
    # Store weights, not one dense quadratic tensor per target.
    diag=p.diagonal()
    variance=diag[:,None]+diag[None,:]-2*p
    spread=np.sqrt(np.maximum(0,variance))
    t=a.sum(1)
    mean=p@a
    if np.ptp(t)==0:
        np.testing.assert_allclose(mean,a-a.mean(0),atol=1.e-12)
    # Every incidence column differs from its projection by a common vector.
    # This also holds with unequal block sizes.
    offset=(mean-a).mean(1)
    np.testing.assert_allclose(mean,a+offset[:,None],atol=1.e-12)
    hit=a@(1-a).T
    v=hit>0
    # Two identical projector rows can be recognized in exact arithmetic.
    # Their difference is orthogonal to all column contrasts iff their
    # corresponding incidence rows differ by the same constant everywhere.
    constant=(a.sum(1)==len(a.T))[:,None] & (a.sum(1)==0)[None,:]
    degenerate=constant[v]
    if not np.all(spread[v][~degenerate]>0):raise ArithmeticError('Projection precision')
    gain=np.divide((1+offset[:,None]-offset[None,:])[v],spread[v],
                   out=np.zeros(v.sum()),where=~degenerate)
    rep_sd=np.sqrt(1/c[ids,None]+1/c[None,ids])
    counts=hit[v].astype(float)
    p1=int(a[:,0].sum())
    assert counts.sum()==cols*p1*(rows-p1)
    if not np.ptp(t):assert gain.min()>=1/np.sqrt(2)-1.e-10
    return counts/counts.sum(),gain,1/rep_sd[v]


def expected(layout,d):
    a=template(layout)
    geometry(a)
    d=np.asarray(d,dtype=float)
    if not np.isfinite(d).all():raise ValueError('Finite input contrast required')
    u,ids,c=np.unique(a,axis=0,return_inverse=True,return_counts=True)
    h=two_axes(u,c)
    x=d/np.sqrt(2.)
    if h is not None:
        size=int(h.sum());repeat=int(c[0])
        common=ndtr(np.sqrt(repeat)*x)
        cross=ndtr(np.sqrt(repeat*size/(size-1))*x)
        return np.stack([ndtr(x),common,.5*(common+cross)],axis=-1)
    w,g,v=_law(*a.shape,a.astype(np.uint8).tobytes())
    return np.stack([ndtr(x),ndtr(d[...,None]*v)@w,ndtr(d[...,None]*g)@w],axis=-1)


def numerical(layout,d,n,seed):
    """Generate fresh Gaussian scores and independent, equiprobable targets."""
    from scipy.stats import rankdata
    a=template(layout)
    p=geometry(a)[0]
    rng=np.random.default_rng(seed)
    u,ids,c=np.unique(a,axis=0,return_inverse=True,return_counts=True)
    ids=ids.ravel()
    t=_operator(a)
    group=(ids[:,None]==ids[None,:])/c[ids,None]
    g=[]
    for j in range(0,n,512):
        m=min(n-j,512)
        key=rng.integers(a.shape[1],size=m)
        y=a[:,key].T
        x=rng.standard_normal(y.shape)+d*y
        z=np.stack([x,x@group,x@t],axis=1)
        votes=z@a
        assert np.all(np.ptp(votes-votes[:,0:1],axis=-1)<1.e-9)
        val=(rankdata(z,axis=-1)*y[:,None]).sum(-1)
        g.append((val-.5*p*(p+1))/(p*(len(a)-p)))
    ar=np.concatenate(g)
    return ar.mean(0),ar.std(0,ddof=1)/np.sqrt(n)
