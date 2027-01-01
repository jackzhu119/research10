"""Retrospective fixed-score transport across two measured decision designs.

Every retained position in either recipient gets one of the *same* role scores
for a given source. Omitted positions make no contribution and are excluded
from AUC, not filled with a neutral observation for computing ranks. The
intended key is required to form roles. This is not a deployment decoder.
"""
import numpy as np

FIELDS=('actual','placement','counts','geometry','source','design','from_zero','from_one',
        'observed_zero','observed_one','permuted_zero','permuted_one','q00','q01','q10','q11')


def validate(s,m,y):
    a=np.asarray(s)
    d=np.asarray(m)
    if (a.ndim!=1 or not a.size or a.dtype.kind not in 'iuf' or not np.isfinite(a).all()or
        d.ndim!=2 or len(d)!=len(a) or d.shape[1]<2 or d.dtype.kind not in 'biuf' or
        not np.isin(d,[0,1]).all() or not d.any(1).all() or
        type(y)is not int or not 0<=y<d.shape[1] or np.unique(d[:,y]).size!=2):
        raise ValueError('Require a score per display, binary option masks and both roles for the requested item')
    return a.astype(float),d.astype(float),y


def credit(s,d,y):
    t=s@d
    if not np.isfinite(t).all():raise ValueError("Scale your scores before summing")
    best=t>=t.max(-1,keepdims=True)-1.e-12
    return best[...,y]/best.sum(-1)


def effects(a0,a1,p0,p1,q00,q01,q10,q11):
    """0 is the reference, 1 the comparison. First Q index is the layout."""
    obs=a1-a0
    position=obs-(p1-p0)
    counts=(p1-q11)-(p0-q00)
    geom=((q11-q01)+(q10-q00))/2
    source=((q11-q10)+(q01-q00))/2
    if not np.allclose(position+counts+geom+source,obs,rtol=0,atol=1e-12):
        raise ArithmeticError('Crossed term identity failed')
    return dict(zip(FIELDS,(obs,position,counts,geom,source,counts+geom,q10-q00,q11-q01,
                            a0,a1,p0,p1,q00,q01,q10,q11)))


def role_tables(a,b):
    data=[validate(*arm)for arm in (a,b)]
    if data[0][1].shape!=data[1][1].shape:
        raise ValueError("Use equal pre-specified budgets and grids of the same size")
    positions=[[np.flatnonzero(d[:,y]==v)for v in (0,1)]for s,d,y in data]
    shared=[min(map(len,q))for q in zip(*positions)]
    return data,positions,shared


def replay(data,idx,n,rng,draws,check=False):
    """Use common thinned physical positions and score samples, independently
    permuted within each role. Return literal vote tables for verification.
    """
    def perm(v):return rng.permuted(np.broadcast_to(v,(draws,len(v))),axis=1)
    pos=[[perm(u)for u in row]for row in idx]
    vals=[[perm(s[u])for u in row]for (s,d,y),row in zip(data,idx)]
    ii=np.arange(draws)[:,None]
    table=[]
    for i,(s,d,y)in enumerate(data):
        main=np.zeros((draws,len(s)))
        retained=np.zeros_like(main,bool)
        q=[np.zeros_like(main)for j in range(2)]
        for v,m in enumerate(n):
            display=pos[i][v]
            main[ii,display]=vals[i][v]
            retained[ii,display[:,:m]]=True
            for j in range(2):
                q[j][ii,display[:,:m]]=vals[j][v][:,:m]
        table.append((main,retained,*q))
    if check:
        for i,(s,d,y)in enumerate(data):
            main,keep,*q=table[i]
            for v,k in enumerate(n):
                role=(d[:,y]==v)
                if not np.array_equal(np.sort(main[:,role],1),np.broadcast_to(np.sort(s[role]),main[:,role].shape)):
                    raise ArithmeticError("Missed a role score")
                for j in range(2):
                    a=q[j][keep&role].reshape(draws,k)
                    if not np.array_equal(np.sort(a,1),np.sort(vals[j][v][:,:k],1)):
                        raise ArithmeticError("Nonidentical source assignment")
    return table


def estimate(zero,one,seed=759,batches=16,draws=256):
    if any(type(k)is not int or k<1 for k in (batches,draws)):
        raise ValueError("Use positive integer draw and batch counts")
    data,idx,n=role_tables(zero,one)
    rng=np.random.default_rng(seed)
    a0,a1=[credit(s,d,y)for s,d,y in data]
    out=[]
    for b in range(batches):
        tables=replay(data,idx,n,rng,draws,check=b==0)
        values=[]
        for (_,d,y),(main,keep,q0,q1)in zip(data,tables):
            z=np.vstack([main,q0,q1])
            values.append(credit(z,d,y).reshape(3,draws).mean(1))
        (p0,q00,q01),(p1,q10,q11)=values
        r=effects(a0,a1,p0,p1,q00,q01,q10,q11)
        out.append([r[f]for f in FIELDS])
    return np.asarray(out),np.array(n)
