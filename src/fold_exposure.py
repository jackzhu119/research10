"""Known-count diagnostic restricted to a fold's training role bits.
No stimulus colors or coordinates, no held-out answers.
"""
import numpy as np


def predict(train,groups,n,k):
    a=np.asarray(train)
    g=np.asarray(groups)
    if (a.ndim!=1 or a.dtype.kind not in 'iu' or not np.isin(a,[-1,0,1]).all()or
        g.dtype.kind not in 'iu' or g.ndim!=2 or n<2 or not 0<k<n or g.shape[1]%n):
        raise ValueError("Need train-only -1/0/1 array and whole disjoint cycles")
    g=g.reshape(-1,n)
    if g.size and (min(g.ravel())<0 or g.max()>=len(a) or len(np.unique(g))!=g.size):
        raise ValueError('Overlapping or out-of-range slots')
    visible=a[g]
    m=(visible==-1).sum(1)
    r=k-(visible==1).sum(1)
    valid=(r>=0)&(r<=m)
    ok=valid&(m>0)
    q=np.full(len(a),k/n)
    force=np.zeros(len(a),np.int8)
    q[g[ok]]=(r[ok]/m[ok])[:,None]
    force[g[ok]]=np.where(r[ok]==0,-1,np.where(r[ok]==m[ok],1,0))[:,None]
    return q,force,int(((~valid)&(m>0)).sum())


def probe(y,ids,fold,n=13,k=2,check=False):
    y=np.asarray(y);fold=np.asarray(fold)
    if y.ndim!=1 or y.shape!=fold.shape or not np.isin(y,[0,1]).all() or fold.dtype.kind not in 'iu':
        raise ValueError('Invalid held-fold ledger')
    prob=np.full(len(y),np.nan);hard=np.zeros(len(y),np.int8)
    bad=0
    for j in np.unique(fold):
        hold=fold==j
        def use(v):return predict(np.where(hold,-1,v.astype(int)),ids,n,k)
        a,b,count=use(y)
        if check:
            tamper=y.copy();tamper[hold]=1-tamper[hold]
            c,d,e=use(tamper)
            assert np.array_equal(a,c)and np.array_equal(b,d)and count==e
        prob[hold]=a[hold];hard[hold]=b[hold]
        bad+=count
    assert np.isfinite(prob).all()
    return prob,hard,bad


def combine(raw,force):
    if not np.isfinite(raw).all()or not np.isin(force,[-1,0,1]).all()or raw.shape!=force.shape:
        raise ValueError('Invalid margins or force flags')
    return np.where(force<0,-np.inf,np.where(force>0,np.inf,raw))


def pairs(y,fold,n,scores):
    """All matched within-character positive-negative comparisons.
    Do not exclude or repair a cycle based on its label counts.
    """
    y=np.asarray(y);fold=np.asarray(fold)
    if (y.ndim!=2 or y.shape!=fold.shape or y.shape[1]%n or not np.isin(y,[0,1]).all()or
        any(a.shape!=y.shape or np.isnan(a).any()for a in scores.values())):
        raise ValueError("Need rectangular complete characters")
    keys=list(scores)
    rec=np.zeros((len(y),4,len(keys)+1),np.int64)
    for i,labels in enumerate(y):
        pos=np.flatnonzero(labels==1);neg=np.flatnonzero(labels==0)
        together=fold[i,pos,None]==fold[i,neg]
        cycle=pos[:,None]//n==neg//n
        masks=[together,together&cycle,np.ones_like(together),~cycle]
        rec[i,:,0]=[2*m.sum()for m in masks]
        for j,value in enumerate(scores.values(),1):
            a=value[i,pos,None];b=value[i,neg]
            credit=2*(a>b)+(a==b)
            for l,m in enumerate(masks):rec[i,l,j]=credit[m].sum()
    return keys,rec


def summarize(keys,rec):
    a=rec.sum(0)
    if np.any(a[:,0]<=0):raise ValueError('Missing paired comparisons')
    out=dict(pairs=int(a[0,0]//2),within_pairs=int(a[1,0]//2))
    for i,row in enumerate(a):
        prefix=['','cycle_','all_','cross_'][i]
        for k,w in zip(keys,row[1:]):out[prefix+k]=w/row[0]
    return out
